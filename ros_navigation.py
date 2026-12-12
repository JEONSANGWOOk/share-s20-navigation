"""Publish simulator telemetry to ROS 2 and run ordered Nav2 actions."""
import base64
from array import array
import json
import math
import os
from pathlib import Path as FilePath
import socket
import time
import zlib

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped, Twist, TwistStamped
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import BackUp, ComputePathToPose, DriveOnHeading, FollowPath, NavigateToPose, Spin
from nav2_msgs.msg import SpeedLimit
from nav2_msgs.srv import IsPathValid, ManageLifecycleNodes
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import BatteryState, Image, JointState, LaserScan, PointCloud2, PointField
from slam_toolbox.srv import Reset
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformException, TransformListener

from plan_route import ORIGIN, SIZE, clear_straight_segment, obstacle_edit_masks, rounded_waypoint, straighten_route
import drive_settings
import robot_profile
from navigation_trace import NavigationTrace, ros_values
from robot_description import MOMA_URDF, publish_description

SIM = ("127.0.0.1", 47831)
BRIDGE = ("127.0.0.1", 47832)
STRAIGHT_LOOKAHEAD_M = .30


def yaw(q):
    return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))


def rotate(x, y, angle):
    c, s = math.cos(angle), math.sin(angle)
    return c*x-s*y, s*x+c*y


def obstacle_clearances(points, half_length, half_width):
    """Distances from the front, rear and sides of the body in the LiDAR plane."""
    x, y = points.T
    across_body = abs(y) <= half_width
    along_body = abs(x) <= half_length
    front = (x - half_length)[across_body & (x >= 0.)]
    rear = (-x - half_length)[across_body & (x < 0.)]
    side = (abs(y) - half_width)[along_body]
    return tuple(values.min(initial=math.inf) for values in (front, rear, side))


def limit_obstacle_velocity(linear, angular, clearances):
    front, rear, side = clearances
    stop = drive_settings.OBSTACLE_STOP_M
    if (side <= stop or (linear > 0. and front <= stop)
            or (linear < 0. and rear <= stop)
            or (angular and min(front, rear) <= stop)):
        return 0., 0.
    if linear > 0. and front <= drive_settings.FRONT_SLOWDOWN_M:
        linear *= drive_settings.FRONT_SLOWDOWN_RATIO
    return linear, angular


def orient(q, angle):
    q.z = math.sin(angle / 2)
    q.w = math.cos(angle / 2)


def merge_navigation_map(grid, resolution, origin, map_from_odom, floor, obstacles, prior_bounds,
                         cleared=None):
    """Extend the SLAM map with surveyed floor and apply explicit simulator edits."""
    x, y = rotate(prior_bounds[:, 0], prior_bounds[:, 1], map_from_odom[2])
    x, y = rotate(x + map_from_odom[0] - origin[0], y + map_from_odom[1] - origin[1], -origin[2])
    lower = np.minimum(np.floor(np.array([x.min(), y.min()]) / resolution).astype(int), 0)
    upper = np.maximum(np.ceil(np.array([x.max(), y.max()]) / resolution).astype(int), grid.shape[::-1])
    x, y = np.meshgrid(
        (np.arange(lower[0], upper[0]) + .5) * resolution,
        (np.arange(lower[1], upper[1]) + .5) * resolution,
    )
    x, y = rotate(x, y, origin[2])
    x, y = rotate(x + origin[0] - map_from_odom[0], y + origin[1] - map_from_odom[1],
                  -map_from_odom[2])
    ix = np.floor((x - ORIGIN[0]) / SIZE).astype(int)
    iy = np.floor((y - ORIGIN[1]) / SIZE).astype(int)
    inside = (ix >= 0) & (iy >= 0) & (ix < floor.shape[0]) & (iy < floor.shape[1])
    walls = np.zeros(ix.shape, dtype=bool)
    walls[inside] = obstacles[ix[inside], iy[inside]]
    result = np.full(ix.shape, -1, dtype=np.int8)
    result[inside] = np.where(floor[ix[inside], iy[inside]], 0, -1)
    x0, y0 = -lower
    live = result[y0:y0+grid.shape[0], x0:x0+grid.shape[1]]
    live[grid >= 0] = grid[grid >= 0]
    if cleared is not None:
        clear_cells = np.zeros(ix.shape, dtype=bool)
        clear_cells[inside] = (cleared & floor)[ix[inside], iy[inside]]
        result[clear_cells] = 0
    result[walls] = 100
    dx, dy = rotate(*(lower * resolution), origin[2])
    return result, (origin[0] + dx, origin[1] + dy), int(np.count_nonzero(walls))


class NavigationBridge(Node):
    def __init__(self):
        super().__init__("s20_simulator_bridge")
        self.trace = NavigationTrace("ros2", robot_profile.robot_name())
        self.trace_route = None
        self.trace_actions = {}
        self.last_velocity_decision = None
        self.trace.emit("session_started", node=self.get_name(), ros_domain_id=os.getenv("ROS_DOMAIN_ID"),
                        rmw=os.getenv("RMW_IMPLEMENTATION"))
        self.link = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.link.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 262144)
        self.link.bind(BRIDGE)
        self.link.setblocking(False)
        self.scan_pub = self.create_publisher(LaserScan, "scan", qos_profile_sensor_data)
        self.mapping_scan_pub = self.create_publisher(LaserScan, "/s20/slam_scan", qos_profile_sensor_data)
        self.odom_pub = self.create_publisher(Odometry, "odom", 10)
        self.is_m20 = robot_profile.robot_name() == "m20"
        self.lidar_link = None
        if self.is_m20:
            self.lidar_link = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.lidar_link.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 524288)
            self.lidar_link.bind((BRIDGE[0], BRIDGE[1] + 1))
            self.lidar_link.setblocking(False)
            self.create_timer(.10, self.receive_lidar_clouds)
        self.dock_pub = self.create_publisher(MarkerArray, "/s20/charging_dock", 10) if self.is_m20 else None
        self.battery_pub = self.create_publisher(BatteryState, "/s20/battery_state", 10) if self.is_m20 else None
        self.lidar_clouds = {
            name: self.create_publisher(PointCloud2, f"/s20/m20/lidar/{name}/points", qos_profile_sensor_data)
            for name in ("front", "rear")
        } if self.is_m20 else {}
        self.camera_images = {
            name: self.create_publisher(Image, f"/s20/m20/camera/{name}/image_raw", qos_profile_sensor_data)
            for name in ("front", "rear")
        } if self.is_m20 else {}
        self.dock_published_at = 0.
        self.nav_map_pub = self.create_publisher(
            OccupancyGrid, "/s20/nav_map", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.line_tape_pub = self.create_publisher(
            Path, "/s20/line_tape", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.tf_pub = TransformBroadcaster(self)
        self.static_pub = StaticTransformBroadcaster(self)
        laser = TransformStamped()
        laser.header.stamp = self.get_clock().now().to_msg()
        laser.header.frame_id, laser.child_frame_id = "base_link", "laser"
        laser.transform.translation.z = robot_profile.laser_height()
        laser.transform.rotation.w = 1.0
        self.static_pub.sendTransform(laser)
        self.trace.emit("topic_published", topic="/tf_static", message_type="TFMessage",
                        data={"parent": "base_link", "child": "laser", "height_m": laser.transform.translation.z})
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.action = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.narrow_planner = ActionClient(self, ComputePathToPose, "compute_path_to_pose")
        self.narrow_controller = ActionClient(self, FollowPath, "follow_path")
        self.straight_drive = ActionClient(self, DriveOnHeading, "drive_on_heading")
        self.backup = ActionClient(self, BackUp, "backup")
        self.door_spin = ActionClient(self, Spin, "spin")
        self.action_names = {
            self.action: "/navigate_to_pose", self.narrow_planner: "/compute_path_to_pose",
            self.narrow_controller: "/follow_path", self.straight_drive: "/drive_on_heading",
            self.backup: "/backup", self.door_spin: "/spin",
        }
        self.door_alignment_heading = None
        self.door_entry_position = None
        self.door_handoff_requested = False
        self.door_plan_retry = None
        self.door_approach_distance = None
        self.door_approach_linear = False
        self.door_turn_target = None
        self.door_turn_check_at = None
        self.door_turn_attempts = 0
        self.door_turn_handoff = False
        self.waypoint_goal = None
        self.straight_waypoint = None
        self.straight_arrived = False
        self.rounded_corner = False
        self.rviz_goal = False
        self.rviz_seed_path = None
        self.rviz_alignment_path = None
        self.goal_position_retried = False
        self.rviz_replanned = False
        self.rviz_path_tracking = False
        self.navigator_path_tracking = False
        self.active_path_geometry = None
        self.path_validity = self.create_client(IsPathValid, "is_path_valid")
        self.active_route_target = None
        self.recovery_attempted = False
        self.backing_up = False
        self.side_escape = False
        self.recovery_pose = None
        self.straight_blocked = False
        self.detour = []
        self.scan_points = np.empty((0, 2))
        self.scan_updated_at = -math.inf
        self.clearances = (math.inf, math.inf, math.inf)
        self.door_obstacle_clearances = None
        self.door_surveyed_lane = None
        self.door_exit_deadline = None
        self.m20_entry_deadline = None
        self.m20_runup = None
        self.odom_pose = None
        self.narrow_plan_handle = None
        self.navigator_state = self.create_client(GetState, "bt_navigator/get_state")
        self.navigator_lifecycle = self.create_client(
            ManageLifecycleNodes, "lifecycle_manager_navigation/manage_nodes",
        )
        self.navigator_startup = None
        self.navigator_startup_failed = False
        self.navigator_ready = False
        self.state_future = None
        self.create_timer(.75, self.watch_navigator)
        self.planner_selector = self.create_publisher(
            String, "planner_selector", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.speed_limit = self.create_publisher(SpeedLimit, "speed_limit", 10)
        self.reset_client = self.create_client(Reset, "slam_toolbox/reset")
        self.reset_id = None
        self.reset_result = None
        self.create_subscription(Twist, "cmd_vel", self.nav_velocity, 10)
        self.create_subscription(TwistStamped, "cmd_vel_stamped",
                                 lambda msg: self.nav_velocity(msg.twist, "/cmd_vel_stamped"), 10)
        self.create_subscription(OccupancyGrid, "map", self.on_map,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Path, "received_global_plan", self.on_controller_path, 10)
        self.create_subscription(PoseStamped, "/s20/rviz_goal",
                                 lambda msg: self.rviz_pose(msg.header.frame_id, msg.pose, "rviz_goal"), 10)
        self.create_subscription(PoseWithCovarianceStamped, "/s20/rviz_initial_pose",
                                 lambda msg: self.rviz_pose(msg.header.frame_id, msg.pose.pose, "rviz_initial_pose"), 10)
        self.create_timer(.02, self.receive)
        self.last_id = None
        self.goal_handle = None
        self.goal_request = None
        self.targets = []
        self.narrow = False
        self.route_narrow = False
        self.waypoint_number = 1
        self.waypoint_labels = None
        self.driving = drive_settings.load()
        self.goal_checker = AsyncParameterClient(self, "/controller_server")
        self.tolerance_applied = (.25, .25)
        self.tolerance_request = None
        self.tolerance_future = None
        self.active_heading_required = True
        self.active_door_stage = ""
        self.applied_narrow = False
        self.mode_applied_at = 0.
        self.mode_futures = []
        self.defer_goal = False
        self.costmaps = [AsyncParameterClient(self, f"/{name}/{name}")
                         for name in ("global_costmap", "local_costmap")]
        self.create_timer(.25, self.publish_mode)
        self.map = None
        self.mesh_obstacles = np.load(FilePath(__file__).with_name("nav_static_obstacles.npy"))
        self.mesh_floor = np.load(FilePath(__file__).with_name("nav_floor_support.npy"))
        self.surveyed_footprints, self.narrow_footprints = robot_profile.navigation_footprints()
        urdf = robot_profile.M20_URDF if self.is_m20 else MOMA_URDF
        self.robot_description = publish_description(self, urdf, articulated=self.is_m20)
        self.trace.emit("topic_published", topic="/robot_description", message_type="String",
                        data={"urdf": str(urdf), "articulated": self.is_m20})
        self.joint_pub = self.create_publisher(JointState, "/joint_states", 10) if self.is_m20 else None
        if self.is_m20:
            from m20_dynamics import JOINTS

            self.joint_names = JOINTS
        self.straight_path_pub = self.create_publisher(Path, "/plan", 10)
        self.active_path_pub = self.create_publisher(
            Path, "/s20/active_path", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.obstacle_edits = [[], []]
        self.edited_walls = self.mesh_obstacles
        self.cleared_obstacles = None
        self.previous_additions = np.zeros_like(self.mesh_obstacles)
        self.cleared_additions = np.zeros_like(self.mesh_obstacles)
        cells = np.argwhere(self.mesh_floor | self.mesh_obstacles)
        minimum = ORIGIN + cells.min(axis=0) * SIZE
        maximum = ORIGIN + (cells.max(axis=0) + 1) * SIZE
        self.prior_bounds = np.array([(x, y) for x in (minimum[0], maximum[0])
                                      for y in (minimum[1], maximum[1])])
        self.wall_map_logged = False
        self.create_timer(1., self.send_map)

    def trace_event(self, event, **fields):
        self.trace.emit(event, route_id=self.trace_route, **fields)

    def trace_publish(self, publisher, message, data=None, *, every=0.):
        publisher.publish(message)
        topic = publisher.topic_name
        self.trace_event("topic_published", topic=topic, sample=topic, every=every,
                         message_type=type(message).__name__, data=ros_values(message) if data is None else data)

    def trace_action(self, client, request):
        api = self.action_names[client]
        route = self.trace_route
        self.trace_event("action_requested", api=api, stage=self.active_door_stage,
                         target=self.active_route_target, interface=type(request).__name__, request=ros_values(request))
        future = client.send_goal_async(request)

        def accepted(response):
            try:
                handle = response.result()
                goal_id = bytes(handle.goal_id.uuid).hex()
                if handle.accepted:
                    if len(self.trace_actions) >= 256:
                        self.trace_actions.pop(next(iter(self.trace_actions)))
                    self.trace_actions[goal_id] = (api, route)
                self.trace.emit("action_acknowledged", route_id=route, api=api,
                                goal_id=goal_id, accepted=handle.accepted)
            except Exception as error:
                self.trace.emit("action_error", route_id=route, api=api, error=str(error))

        future.add_done_callback(accepted)
        return future

    def trace_action_result(self, handle, result):
        goal_id = bytes(handle.goal_id.uuid).hex()
        api, route = self.trace_actions.pop(goal_id, (None, self.trace_route))
        self.trace.emit("action_result", route_id=route, api=api, goal_id=goal_id,
                        status=result.status, result=ros_values(result.result))

    def cancel_action(self, handle, reason, **evidence):
        goal_id = bytes(handle.goal_id.uuid).hex()
        api, route = self.trace_actions.get(goal_id, (None, self.trace_route))
        self.trace.emit("action_cancel_requested", route_id=route, api=api, goal_id=goal_id,
                        reason=reason, evidence=evidence)
        future = handle.cancel_goal_async()

        def canceled(response):
            try:
                data = ros_values(response.result())
            except Exception as error:
                data = {"error": str(error)}
            self.trace.emit("action_cancel_result", route_id=route, api=api, goal_id=goal_id, result=data)

        future.add_done_callback(canceled)

    def trace_parameters(self, client, node, parameters):
        return self.trace_api(node + "/set_parameters",
                              {parameter.name: parameter.value for parameter in parameters},
                              lambda: client.set_parameters(parameters))

    def trace_service(self, client, request, api, *, every=0.):
        return self.trace_api(api, ros_values(request), lambda: client.call_async(request), every=every)

    def trace_api(self, api, request, call, *, every=0.):
        route = self.trace_route
        self.trace_event("service_requested", api=api, request=request, every=every, sample=api)
        future = call()

        def responded(response):
            try:
                data = ros_values(response.result())
            except Exception as error:
                data = {"error": str(error)}
            self.trace.emit("service_result", route_id=route, api=api, result=data, every=every, sample=api)

        future.add_done_callback(responded)
        return future

    def send(self, message):
        if message["type"] in {"status", "route_progress", "route_result", "nav_mode", "reset_result"}:
            self.trace_event("simulator_message_sent", data=message)
        payload = json.dumps(message, separators=(",", ":")).encode()
        if len(payload) <= 65000:
            self.link.sendto(payload, SIM)

    def nav_velocity(self, msg, topic="/cmd_vel"):
        door_control = self.is_m20 and any(duration is not None for duration in (
            self.m20_runup, self.m20_entry_deadline, self.door_exit_deadline,
        ))
        accepted = self.recovery_pose is None and not door_control
        message_type = "TwistStamped" if topic == "/cmd_vel_stamped" else "Twist"
        self.trace_event("topic_received", topic=topic, sample=topic, every=.5, message_type=message_type,
                         data={"linear_x": msg.linear.x, "angular_z": msg.angular.z, "used": accepted})
        if accepted:
            self.velocity(msg)

    def velocity(self, msg):
        m20_approach = self.is_m20 and self.active_door_stage == "door_approach"
        door_passage = self.active_door_stage in {"door_entry", "door_exit", "door_approach"}
        if m20_approach:
            door_passage = False
        linear = msg.linear.x if door_passage else max(0., msg.linear.x)
        angular = 0. if self.straight_waypoint is not None and self.door_turn_target is None else msg.angular.z
        if self.backing_up:
            linear, angular = min(0., msg.linear.x), 0.
        if self.door_turn_target is not None:
            linear = 0.
        if self.straight_blocked:
            linear = angular = 0.
        if self.straight_waypoint is not None and self.door_turn_target is None:
            x, y, heading = self.straight_waypoint
            remaining, _ = rotate(x - self.odom_pose[0], y - self.odom_pose[1], -heading)
            linear = min(linear, max(0., remaining * 2.)) if not self.straight_arrived else 0.
        clearances = self.clearances
        if door_passage and self.door_obstacle_clearances is not None:
            # The simulator and Nav2 still check the full robot footprint against the doorway.
            clearances = self.door_obstacle_clearances
        if self.backing_up and self.side_escape and (
            self.recovery_pose is not None or self.reverse_increases_side_clearance()
        ):
            clearances = (*clearances[:2], math.inf)
        rviz_heading_override = self.rviz_path_tracking and not (self.is_m20 and not self.narrow)
        following_line = rviz_heading_override or (self.straight_waypoint is not None and not self.is_m20)
        if (not m20_approach and following_line and self.active_path_geometry is not None and self.door_turn_target is None
                and linear > .05 and abs(angular) <= .35 and min(clearances) > .45):
            correction = self.straight_heading_command()
            if correction is not None:
                angular = correction
        requested = (linear, angular)
        forward_limit, reverse_limit, turn_limit = drive_settings.limits(self.driving, self.narrow)
        linear = max(-reverse_limit, min(forward_limit, linear))
        angular = max(-turn_limit, min(turn_limit, angular))
        capped = (linear, angular)
        linear, angular = limit_obstacle_velocity(linear, angular, clearances)
        decision = ("obstacle_stop" if capped != (0., 0.) and (linear, angular) == (0., 0.)
                    else "front_slowdown" if linear != capped[0]
                    else "drive_settings_limit" if capped != requested else "pass")
        front, rear, side = clearances
        stop_distance = drive_settings.OBSTACLE_STOP_M
        reasons = []
        if decision == "obstacle_stop":
            if side <= stop_distance:
                reasons.append("side_clearance")
            if front <= stop_distance and (requested[0] > 0. or requested[1]):
                reasons.append("front_clearance")
            if rear <= stop_distance and (requested[0] < 0. or requested[1]):
                reasons.append("rear_clearance")
        elif decision == "front_slowdown":
            reasons.append("front_slowdown_threshold")
        changed = decision != self.last_velocity_decision
        self.last_velocity_decision = decision
        self.trace_event("velocity_decision", every=0. if changed else .5, decision=decision, reasons=reasons,
                         input=requested, output=(linear, angular), stage=self.active_door_stage,
                         clearances_m=dict(zip(("front", "rear", "side"), clearances)),
                         thresholds_m={"stop": drive_settings.OBSTACLE_STOP_M, "slow": drive_settings.FRONT_SLOWDOWN_M},
                         scan="door_obstacles" if door_passage and self.door_obstacle_clearances is not None else "full")
        self.send({"type": "velocity", "linear": linear, "angular": angular,
                   "turn_heading": self.door_turn_target, "door_passage": door_passage,
                   "waypoint_pivot": self.is_m20 and not self.narrow and not self.active_door_stage
                   and self.door_turn_target is not None})

    def publish_mode(self):
        if self.defer_goal and self.targets:
            target = self.targets[0]
            stage = target[4] if len(target) > 4 else ""
            door_mode = stage in {"door_entry", "door_exit"} or (stage == "door_approach" and not self.is_m20)
            self.narrow = self.route_narrow or door_mode
        self.trace_publish(self.planner_selector, String(data="Narrow" if self.narrow else "GridBased"), every=1.)
        limit = SpeedLimit()
        limit.header.stamp = self.get_clock().now().to_msg()
        limit.speed_limit = drive_settings.limits(self.driving, self.narrow)[0]
        if self.rounded_corner == 1:
            limit.speed_limit = min(limit.speed_limit, .40)
        limit.percentage = False
        self.trace_publish(self.speed_limit, limit, every=1.)
        if self.narrow != self.applied_narrow and not self.mode_futures:
            if not all(client.services_are_ready() for client in self.costmaps):
                return
            footprint = robot_profile.footprint(self.narrow)
            inflation = drive_settings.NARROW_INFLATION if self.narrow else drive_settings.CORRIDOR_INFLATION
            footprint_parameter = Parameter("footprint", value=footprint)
            self.mode_futures = [
                self.trace_parameters(self.costmaps[0], "/global_costmap/global_costmap", [footprint_parameter] + [
                    Parameter(name, value=value) for name, value in inflation.items()
                ]),
                self.trace_parameters(self.costmaps[1], "/local_costmap/local_costmap", [footprint_parameter]),
            ]
            self.requested_narrow = self.narrow
            return
        if self.mode_futures and all(future.done() for future in self.mode_futures):
            good = all(all(item.successful for item in future.result().results) for future in self.mode_futures)
            self.mode_futures = []
            if not good:
                self.defer_goal = False
                self.targets.clear()
                self.finish_route("Nav2 could not update the footprint.")
                return
            self.applied_narrow = self.requested_narrow
            self.mode_applied_at = time.monotonic()
            self.get_logger().info(f"Narrow footprint active: {self.applied_narrow}")
        tolerance_ready = self.update_goal_tolerance()
        if (self.defer_goal and tolerance_ready and self.navigator_ready and self.narrow == self.applied_narrow
                and not self.mode_futures and time.monotonic() - self.mode_applied_at >= 1.25):
            self.defer_goal = False
            self.send({"type": "nav_mode", "narrow": self.narrow})
            self.next_target()

    def update_goal_tolerance(self):
        required = self.active_heading_required
        stage_name = self.active_door_stage
        if self.defer_goal and self.targets:
            required = len(self.targets[0]) > 3 and bool(self.targets[0][3])
            stage_name = self.targets[0][4] if len(self.targets[0]) > 4 else ""
        if self.is_m20 and stage_name == "door_approach":
            required = False
        target = (self.driving["goal_xy"],
                  math.radians(self.driving["goal_yaw_deg"]) if required else math.pi)
        if stage_name == "door_entry" or (stage_name == "door_approach" and not self.is_m20):
            return True
        if self.tolerance_future is not None:
            if not self.tolerance_future.done():
                return False
            results = self.tolerance_future.result().results
            self.tolerance_future = None
            if not all(result.successful for result in results):
                if self.defer_goal:
                    self.defer_goal = False
                    self.targets.clear()
                    self.finish_route("Nav2 could not set the goal tolerance.")
                return False
            self.tolerance_applied = self.tolerance_request
        if all(abs(a-b) < .0001 for a,b in zip(target, self.tolerance_applied)):
            return True
        if self.navigator_ready and self.goal_checker.services_are_ready():
            self.tolerance_request = target
            self.tolerance_future = self.trace_parameters(self.goal_checker, "/controller_server", [
                Parameter("position_goal_checker.xy_goal_tolerance", value=target[0]),
                Parameter("general_goal_checker.xy_goal_tolerance", value=target[0]),
                Parameter("general_goal_checker.yaw_goal_tolerance", value=target[1]),
            ])
        return False

    def watch_navigator(self):
        if self.state_future is not None:
            if not self.state_future.done():
                return
            result = self.state_future.result()
            self.navigator_ready = result.current_state.id == State.PRIMARY_STATE_ACTIVE
            self.state_future = None
        if self.navigator_state.service_is_ready():
            self.state_future = self.trace_service(self.navigator_state, GetState.Request(), "/bt_navigator/get_state", every=5.)
        if (not self.navigator_ready and self.navigator_startup is None and self.map is not None
                and self.buffer.can_transform("odom", "base_link", Time())
                and self.navigator_lifecycle.service_is_ready()):
            self.navigator_startup = self.trace_service(
                self.navigator_lifecycle, ManageLifecycleNodes.Request(command=ManageLifecycleNodes.Request.STARTUP),
                "/lifecycle_manager_navigation/manage_nodes")
            self.navigator_startup.add_done_callback(self.on_navigator_startup)

    def on_navigator_startup(self, future):
        self.navigator_startup_failed = not future.result().success
        if self.navigator_startup_failed:
            self.get_logger().error("Nav2 startup failed after odometry was available.")
            if self.defer_goal:
                self.defer_goal = False
                self.finish_route("Nav2 activation failed. See nav2.log.")

    def telemetry(self, message):
        x, y, angle = map(float, message["pose"])
        self.odom_pose = (x, y, angle)
        if self.door_turn_target is not None and self.goal_handle is not None and not self.door_turn_handoff:
            error = math.remainder(self.door_turn_target - angle, 2 * math.pi)
            threshold = .20 if self.straight_waypoint is not None or self.active_door_stage == "door_entry" else .5
            rolling_alignment = self.m20_waypoint_alignment()
            if rolling_alignment:
                threshold = 1.25
            if (abs(error) <= math.radians(threshold)
                    and (not rolling_alignment or abs(message["velocity"][1]) <= .05)):
                self.door_turn_handoff = True
                self.cancel_action(self.goal_handle, "heading_reached", error_rad=error,
                                   tolerance_rad=math.radians(threshold), yaw_rate_rad_s=message["velocity"][1])
        if self.door_turn_check_at is not None and time.monotonic() >= self.door_turn_check_at:
            self.door_turn_check_at = None
            self.check_door_turn()
        stamp = self.get_clock().now().to_msg()
        if self.dock_pub is not None and "dock" in message and time.monotonic() - self.dock_published_at >= .25:
            self.dock_published_at = time.monotonic()
            self.publish_dock(message["dock"], stamp)
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id, odom.child_frame_id = stamp, "odom", "base_link"
        odom.pose.pose.position.x, odom.pose.pose.position.y = x, y
        orient(odom.pose.pose.orientation, angle)
        odom.twist.twist.linear.x, odom.twist.twist.angular.z = map(float, message["velocity"])
        tf = TransformStamped()
        tf.header, tf.child_frame_id = odom.header, odom.child_frame_id
        tf.transform.translation.x, tf.transform.translation.y = x, y
        tf.transform.rotation = odom.pose.pose.orientation
        self.tf_pub.sendTransform(tf)
        self.trace_event("topic_published", topic="/tf", sample="/tf", every=1., message_type="TFMessage",
                         data={"parent": "odom", "child": "base_link", "m20_links": len(message.get("bodies", ()))})
        self.trace_publish(self.odom_pub, odom, {"pose": self.odom_pose, "velocity": message["velocity"], "frame": "odom"}, every=.5)
        if self.joint_pub is not None and "joints" in message:
            position, velocity, effort = message["joints"]
            joints = JointState(name=self.joint_names, position=position, velocity=velocity, effort=effort)
            joints.header.stamp = stamp
            self.trace_publish(self.joint_pub, joints, {"count": len(position), "name": self.joint_names, "position": position}, every=1.)
            frames = []
            for name, xyz, quaternion in message["bodies"]:
                frame = TransformStamped()
                frame.header.stamp, frame.header.frame_id = stamp, "base_link"
                frame.child_frame_id = "m20_body" if name == "base_link" else name
                frame.transform.translation.x, frame.transform.translation.y, frame.transform.translation.z = xyz
                frame.transform.rotation.w, frame.transform.rotation.x, frame.transform.rotation.y, frame.transform.rotation.z = quaternion
                frames.append(frame)
            self.tf_pub.sendTransform(frames)
        scan = LaserScan()
        scan.header.stamp, scan.header.frame_id = stamp, "laser"
        scan.angle_min, scan.angle_increment = -math.pi, 2*math.pi/240
        scan.angle_max = scan.angle_min + 239*scan.angle_increment
        scan.scan_time = .1
        scan.range_min, scan.range_max = .06, 7.
        ranges = np.asarray(message["ranges"])
        scan.ranges = [max(.06, float(r)) if r else float("inf") for r in message["ranges"]]
        self.trace_publish(self.scan_pub, scan, {"frame": scan.header.frame_id, "beams": len(scan.ranges), "returns": int(np.count_nonzero(ranges > 0.))}, every=1.)
        if "mapping_ranges" in message:
            scan.ranges = [max(.06, float(r)) if r else float("inf") for r in message["mapping_ranges"]]
        self.trace_publish(self.mapping_scan_pub, scan, {"frame": scan.header.frame_id, "beams": len(scan.ranges)}, every=1.)
        angles = -math.pi + np.flatnonzero(ranges > 0.) * (2 * math.pi / 240)
        self.scan_points = ranges[ranges > 0., None] * np.column_stack((np.cos(angles), np.sin(angles)))
        self.scan_updated_at = time.monotonic()
        half_length, half_width = robot_profile.half_extents(self.applied_narrow)
        self.clearances = obstacle_clearances(self.scan_points, half_length, half_width)
        if self.recovery_pose is not None:
            self.step_recovery()
        self.door_obstacle_clearances = None
        if "door_obstacle_ranges" in message:
            added = np.asarray(message["door_obstacle_ranges"])
            hits = np.flatnonzero(added > 0.)
            angles = -math.pi + hits * (2 * math.pi / 240)
            points = added[hits, None] * np.column_stack((np.cos(angles), np.sin(angles)))
            self.door_obstacle_clearances = obstacle_clearances(points, half_length, half_width)
        if self.door_exit_deadline is not None:
            self.step_surveyed_door_exit()
        if self.m20_entry_deadline is not None:
            self.step_m20_entry()
        if self.m20_runup is not None:
            self.step_m20_runup()
        if (self.straight_waypoint is not None and self.door_turn_target is None
                and self.goal_handle is not None and not (self.straight_blocked or self.straight_arrived)):
            gx, gy, heading = self.straight_waypoint
            remaining, lateral = rotate(gx - x, gy - y, -heading)
            if self.is_m20:
                tolerance = min(.08, self.driving["goal_xy"])
                reached = remaining <= min(.04, tolerance * .5) and math.hypot(remaining, lateral) <= tolerance
            else:
                reached = remaining <= .04 and abs(lateral) <= .08
            if reached:
                self.straight_arrived = True
                self.velocity(Twist())
                self.cancel_action(self.goal_handle, "straight_target_reached", remaining_m=remaining, lateral_m=lateral)
            elif self.clearances[0] <= min(remaining + .04, drive_settings.OBSTACLE_STOP_M):
                self.straight_blocked = True
                self.send({"type": "velocity", "linear": 0., "angular": 0.})
                self.cancel_action(self.goal_handle, "obstacle_ahead", remaining_m=remaining,
                                   forward_clearance_m=self.clearances[0])
        if (self.goal_handle is not None and not self.door_handoff_requested
                and not self.door_approach_linear and self.in_door_entry_zone()):
            self.door_handoff_requested = True
            self.cancel_action(self.goal_handle, "door_alignment_zone_reached", pose=self.odom_pose,
                               entrance=self.door_entry_position)

    def receive_lidar_clouds(self):
        latest = {}
        for _ in range(8):
            try:
                data, _ = self.lidar_link.recvfrom(65535)
            except (BlockingIOError, ConnectionResetError):
                break
            message = json.loads(data)
            latest[message["sensor"]] = message
        for message in latest.values():
            self.publish_lidar_cloud(message)

    def publish_lidar_cloud(self, message):
        name = message["sensor"]
        publisher = self.lidar_clouds.get(name)
        if publisher is None:
            return
        raw = zlib.decompress(base64.b64decode(message["xyz"]))
        if len(raw) % 12:
            return
        cloud = PointCloud2()
        cloud.header.stamp = self.get_clock().now().to_msg()
        cloud.header.frame_id = f"m20_lidar_{name}"
        cloud.height, cloud.width = 1, len(raw) // 12
        cloud.point_step, cloud.row_step = 12, len(raw)
        cloud.is_dense = True
        cloud.fields = [PointField(name=axis, offset=offset, datatype=PointField.FLOAT32, count=1)
                        for axis, offset in zip("xyz", (0, 4, 8))]
        cloud.data = array("B", raw)
        tf = TransformStamped()
        tf.header.stamp = cloud.header.stamp
        tf.header.frame_id, tf.child_frame_id = "odom", cloud.header.frame_id
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = message["origin"]
        tf.transform.rotation.w, tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z = message["rotation"]
        self.tf_pub.sendTransform(tf)
        self.trace_publish(publisher, cloud, {"frame": cloud.header.frame_id, "points": cloud.width}, every=1.)

    def publish_dock(self, data, stamp):
        from charging_dock import DOCK_BODY_OFFSET, DOCK_SIZE

        x, y, heading = data["pose"]
        x += DOCK_BODY_OFFSET * math.cos(heading)
        y += DOCK_BODY_OFFSET * math.sin(heading)
        sx, sy = data["staging"]
        z = data["z"]
        charging = data["state"] in {"charging", "full"}
        result = MarkerArray()
        for index, shape in enumerate((Marker.CUBE, Marker.ARROW, Marker.TEXT_VIEW_FACING)):
            marker = Marker()
            marker.header.frame_id, marker.header.stamp = "odom", stamp
            marker.ns, marker.id, marker.type = "m20_charging_dock", index, shape
            marker.pose.orientation.w = 1.
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = (
                (.15, .95, .48, 1.) if charging else (.10, .76, .89, 1.)
            )
            if shape == Marker.CUBE:
                marker.pose.position.x = x
                marker.pose.position.y = y
                marker.pose.position.z = z + DOCK_SIZE[2] / 2
                marker.scale.x, marker.scale.y, marker.scale.z = DOCK_SIZE
                orient(marker.pose.orientation, heading)
            elif shape == Marker.ARROW:
                marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = sx, sy, z + .07
                marker.scale.x, marker.scale.y, marker.scale.z = math.hypot(x - sx, y - sy), .075, .065
                orient(marker.pose.orientation, heading)
            else:
                marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = x, y, z + .75
                marker.scale.z = .22
                marker.text = f"M20 dock | {data['state']} | {data['battery']:.0%} SIM"
            result.markers.append(marker)
        self.trace_publish(self.dock_pub, result, {"state": data["state"], "pose": data["pose"]}, every=1.)
        battery = BatteryState()
        battery.header.frame_id, battery.header.stamp = "base_link", stamp
        battery.present = True
        battery.percentage = float(data["battery"])
        battery.voltage = battery.current = battery.temperature = math.nan
        battery.charge = battery.capacity = battery.design_capacity = math.nan
        battery.power_supply_status = (
            BatteryState.POWER_SUPPLY_STATUS_FULL if data["state"] == "full"
            else BatteryState.POWER_SUPPLY_STATUS_CHARGING if charging
            else BatteryState.POWER_SUPPLY_STATUS_DISCHARGING
        )
        self.trace_publish(self.battery_pub, battery, {"percentage": data["battery"], "state": data["state"]}, every=1.)

    def in_door_entry_zone(self):
        if self.door_entry_position is None or self.odom_pose is None:
            return False
        px, py, yaw_now = self.odom_pose
        x, y = self.door_entry_position
        along, lateral = rotate(px - x, py - y, -self.door_alignment_heading)
        yaw_error = abs(math.remainder(yaw_now - self.door_alignment_heading, 2 * math.pi))
        is_m20 = robot_profile.robot_name() == "m20"
        return (-(.16 if is_m20 else .12) <= along <= .05 and abs(lateral) <= (.035 if is_m20 else .018)
                and yaw_error <= math.radians(95.))

    def can_handoff_door_approach(self):
        if (not self.is_m20 or self.active_door_stage != "door_approach" or self.odom_pose is None
                or self.active_route_target is None or not self.targets):
            return False
        entry = self.targets[0]
        if len(entry) < 5 or entry[4] != "door_entry":
            return False
        position = self.odom_pose[:2]
        distance = math.dist(position, self.active_route_target[:2])
        if distance > .32:
            return False
        clear = clear_straight_segment(position, entry[:2], self.narrow_footprints, minimum_length=.025) is not None
        self.trace_event("decision", check="door_entry_handoff", every=.5, sample="door_entry_handoff",
                         distance_to_staging_m=distance, threshold_m=.32, clear_line=clear,
                         result="enter_alignment" if clear else "continue_approach")
        return clear

    def map_transform(self):
        return self.buffer.lookup_transform("map", "odom", Time()).transform

    def rviz_pose(self, frame, pose, kind):
        self.trace_event("topic_received", topic="/s20/" + kind, data={"frame": frame, "pose": ros_values(pose)})
        try:
            transform = self.buffer.lookup_transform("odom", frame, Time()).transform
        except TransformException:
            self.send({"type": "status", "text": "RViz pose ignored: a transform to odom is unavailable."})
            return
        rotation = yaw(transform.rotation)
        x, y = rotate(pose.position.x, pose.position.y, rotation)
        values = (x + transform.translation.x, y + transform.translation.y,
                  math.remainder(yaw(pose.orientation) + rotation, 2 * math.pi))
        self.trace_event("rviz_pose_transformed", source_frame=frame, frame="odom", pose=values)
        if all(math.isfinite(value) for value in values):
            self.send({"type": kind, "pose": values})

    def next_target(self, retry=False, *, clearance_route=False):
        if not self.targets:
            self.finish_route("Nav2 reached all waypoints.", ok=True)
            return
        try:
            transform = self.map_transform()
        except TransformException:
            self.targets.clear()
            self.finish_route("SLAM has not published map -> odom yet.")
            return
        self.active_route_target = self.targets.pop(0)
        self.rviz_alignment_path = None
        if not retry:
            self.goal_position_retried = False
            self.recovery_attempted = False
            self.rviz_replanned = False
            self.detour.clear()
        x, y, heading, *flags = self.active_route_target
        explicit = bool(flags and flags[0])
        self.active_door_stage = flags[1] if len(flags) > 1 else ""
        m20_approach = self.is_m20 and self.active_door_stage == "door_approach"
        if m20_approach:
            explicit = False
        self.active_heading_required = explicit
        self.trace_event("route_stage_selected", index=self.route_index, stage=self.active_door_stage or "waypoint",
                         pose=self.odom_pose, target=(x, y, heading), narrow=self.narrow,
                         heading_required=explicit, retry=retry, from_rviz=self.rviz_goal)
        rviz_position_goal = self.rviz_goal and not self.active_door_stage
        self.rviz_seed_path = None
        approach_heading = heading
        reverse_before_planning = (
            self.odom_pose is not None and math.dist(self.odom_pose[:2], (x, y)) > .08
            if self.is_m20 else self.rviz_goal
        )
        if (reverse_before_planning and not self.active_door_stage and not self.narrow and not retry
                and self.reverse_increases_side_clearance() and self.try_back_out()):
            return
        if not retry and not self.active_door_stage and self.odom_pose is not None and (self.rviz_goal or not self.narrow):
            if (not self.is_m20 and not explicit and self.targets and not any(self.targets[0][4:5])
                    and self.try_rounded_waypoint(x, y, transform)):
                return
            if math.dist(self.odom_pose[:2], (x, y)) <= min(.08, self.driving["goal_xy"]):
                self.finish_straight_waypoint()
                return
            if self.try_straight_waypoint(x, y, transform):
                return
        if m20_approach and self.odom_pose is not None:
            position = self.odom_pose[:2]
            if math.dist(position, (x, y)) <= .08 or self.can_handoff_door_approach():
                self.complete_waypoint()
                return
            footprints = self.narrow_footprints if self.narrow else self.surveyed_footprints
            direct = clear_straight_segment(position, (x, y), footprints, minimum_length=.025)
            self.trace_event("decision", check="m20_door_runup", clear_line=direct is not None,
                             heading=direct, retry=retry, result="forward_line" if not retry and direct is not None else "grid_plan")
            if not retry and direct is not None:
                self.m20_runup = (x, y, direct, time.monotonic() + 45.)
                self.publish_drive_path((position, (x, y)), (direct, direct), transform)
                self.send({"type": "status", "text": "Aligning to the forward approach to the doorway."})
                return
            approach_heading = math.atan2(y - position[1], x - position[0])
        if self.active_door_stage == "door_exit":
            self.drive_through_door(x, y, heading)
            return
        if self.active_door_stage == "door_entry":
            self.door_alignment_heading = heading
            self.door_entry_position = (x, y)
            self.get_logger().info(f"Door staging point: ({x:.3f}, {y:.3f}), heading {heading:.3f}")
            if robot_profile.robot_name() == "m20" and self.odom_pose is not None:
                px, py, _ = self.odom_pose
                distance = math.hypot(x - px, y - py)
                bearing = math.atan2(y - py, x - px)
                if distance <= .06 or (distance <= 1.2 and clear_straight_segment(
                        (px, py), (x, y), self.narrow_footprints, minimum_length=.025) is not None):
                    self.m20_entry_deadline = time.monotonic() + 35.
                    if distance > .06:
                        self.publish_drive_path(((px, py), (x, y)), (bearing, bearing), transform)
                    self.send({"type": "status", "text": "M20 rolling into the door alignment zone."})
                    return
            staged = self.odom_pose is not None and math.dist((x, y), self.odom_pose[:2]) <= .025
            if staged or self.in_door_entry_zone():
                self.align_at_door()
                return
            if self.odom_pose is not None:
                px, py, _ = self.odom_pose
                approach_heading = math.atan2(y - py, x - px)
            if len(flags) > 2:
                approach_heading = flags[2]
                if self.odom_pose is not None and self.start_door_approach():
                    return
            elif robot_profile.robot_name() == "m20" and self.odom_pose is not None:
                if self.start_door_approach():
                    return
        if rviz_position_goal and self.odom_pose is not None:
            px, py, _ = self.odom_pose
            approach_heading = math.atan2(y - py, x - px)
        rotation = yaw(transform.rotation)
        x, y = rotate(x, y, rotation)
        goal = NavigateToPose.Goal()
        if self.narrow:
            goal.behavior_tree = str(FilePath(__file__).with_name("navigate_narrow.xml"))
        elif explicit and not rviz_position_goal:
            config = FilePath(__file__).parent / ".ros-config"
            if self.is_m20:
                config /= "m20"
            goal.behavior_tree = str(config / "navigate_with_heading.xml")
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = x + transform.translation.x
        goal.pose.pose.position.y = y + transform.translation.y
        orient(goal.pose.pose.orientation, approach_heading + rotation)
        if retry and not clearance_route and not self.active_door_stage and not self.narrow:
            self.waypoint_goal = goal
            self.start_waypoint_motion()
            return
        if (self.active_door_stage in {"", "door_runup"} or m20_approach) and self.odom_pose is not None:
            self.waypoint_goal = goal
            request = ComputePathToPose.Goal()
            request.goal = goal.pose
            request.planner_id = "GridBased"
            self.goal_request = self.trace_action(self.narrow_planner, request)
            self.goal_request.add_done_callback(self.on_narrow_plan_goal)
            return
        if self.narrow and self.odom_pose is not None:
            start_x, start_y, start_heading = self.odom_pose
            start_x, start_y = rotate(round(start_x, 4), round(start_y, 4), rotation)
            request = ComputePathToPose.Goal()
            request.goal = goal.pose
            request.start.header = goal.pose.header
            request.start.pose.position.x = start_x + transform.translation.x
            request.start.pose.position.y = start_y + transform.translation.y
            orient(request.start.pose.orientation, start_heading + rotation)
            request.planner_id = {"door_entry": "DoorApproach", "door_approach": "Narrow"}.get(
                self.active_door_stage, "ForwardNarrow"
            )
            request.use_start = True
            if self.active_door_stage == "door_entry":
                direct = approach_heading + rotation
                aligned = heading + rotation
                self.door_plan_retry = (request, iter((
                    (direct + aligned) / 2., aligned,
                    direct - math.pi / 8, direct + math.pi / 8, direct + math.pi,
                )))
            self.goal_request = self.trace_action(self.narrow_planner, request)
            self.goal_request.add_done_callback(self.on_narrow_plan_goal)
            return
        self.navigator_path_tracking = True
        self.goal_request = self.trace_action(self.action, goal)
        self.goal_request.add_done_callback(self.on_goal)

    def obstacle_in_strip(self, reach, reverse=False):
        longitudinal = self.scan_points[:, 0] * (-1 if reverse else 1)
        half_width = robot_profile.half_extents()[1] + .04
        return bool(np.any((longitudinal >= 0.) & (longitudinal <= reach)
                           & (abs(self.scan_points[:, 1]) <= half_width)))

    def waypoint_title(self):
        return "Door transit" if self.active_door_stage else f"Waypoint {self.waypoint_number}"

    def retry_active_waypoint(self, message, *, clearance_route=False):
        self.detour.clear()
        self.send({"type": "status", "text": f"{self.waypoint_title()}: {message}"})
        self.targets.insert(0, self.active_route_target)
        self.next_target(retry=True, clearance_route=clearance_route)

    def try_obstacle_detour(self):
        if self.detour or self.odom_pose is None or self.active_heading_required:
            return False
        start = np.asarray(self.odom_pose[:2])
        goal = np.asarray(self.active_route_target[:2])
        delta = goal - start
        length = np.linalg.norm(delta)
        if length < 1.5:
            return False
        direction = delta / length
        lateral = np.array([-direction[1], direction[0]])
        angle = self.odom_pose[2]
        scan_x, scan_y = rotate(*self.scan_points.T, angle)
        obstacles = np.column_stack((scan_x, scan_y)) + start
        relative = obstacles - start
        mids = relative @ direction
        ahead = (mids > .2) & (mids < 1.25) & (abs(relative @ lateral) < .40)
        if not ahead.any():
            return False
        clear_at = mids[ahead].min() + 1.13
        if clear_at > length - .24:
            return False
        for offset, approach in ((-1.02, .18), (1.02, .18), (-1.02, 0.), (1.02, 0.),
                                 (-1.16, .24), (1.16, .24), (-1.16, -.15), (1.16, -.15)):
            side = lateral * offset
            points = [start, start + side + direction * approach,
                      start + side + direction * clear_at, goal]
            if self.detour_is_clear(points, obstacles):
                self.detour = points[1:]
                self.send({"type": "status", "text": f"{self.waypoint_title()}: obstacle ahead; planning a detour."})
                self.continue_detour()
                return True
        return False

    def detour_is_clear(self, points, obstacles):
        half_length, half_width = robot_profile.half_extents()
        half_length += .01
        half_width += .04
        for start, end in zip(points, points[1:]):
            heading = clear_straight_segment(start, end, self.surveyed_footprints)
            if heading is None:
                return False
            dx, dy = (obstacles - start).T
            forward, lateral = rotate(dx, dy, -heading)
            length = np.linalg.norm(end - start)
            if np.any((forward >= -half_length) & (forward <= length + half_length) & (abs(lateral) <= half_width)):
                return False
        return True

    def continue_detour(self):
        x, y = self.detour[0]
        try:
            transform = self.map_transform()
        except TransformException:
            self.detour.clear()
            self.retry_active_waypoint("SLAM transform unavailable on detour; replanning.")
            return
        if not self.try_straight_waypoint(x, y, transform):
            self.detour.clear()
            self.retry_active_waypoint("detour line unavailable; replanning.")

    def try_back_out(self):
        if (self.active_door_stage or self.recovery_attempted or self.active_route_target is None
                or self.odom_pose is None
                or time.monotonic() - self.scan_updated_at > .5):
            return False
        x, y, heading = self.odom_pose
        side_escape = (self.is_m20 or self.rviz_goal) and not self.narrow and self.reverse_increases_side_clearance()
        rolling_recovery = self.is_m20 and not self.narrow
        stop = drive_settings.OBSTACLE_STOP_M
        if ((not rolling_recovery and not self.backup.server_is_ready())
                or (self.is_m20 and self.clearances[2] <= stop and not side_escape)):
            return False
        half = robot_profile.half_extents()
        lengths = (.36, .48, .60, .72, .84) if rolling_recovery else (.36,)
        for travel in lengths:
            rear = (x - travel * math.cos(heading), y - travel * math.sin(heading))
            reach = half[0] + travel + (stop if self.is_m20 else .12)
            options = {"lateral_margin": 0.} if self.is_m20 else {}
            if (self.obstacle_in_strip(reach, reverse=True)
                    or clear_straight_segment((x, y), rear, self.surveyed_footprints, **options) is None):
                return False
            if not rolling_recovery:
                break
            target = self.active_route_target[:2]
            desired = math.atan2(target[1] - rear[1], target[0] - rear[0])
            error = math.remainder(desired - heading, 2 * math.pi)
            projected = self.scan_points + [travel, 0.]
            if all(min(obstacle_clearances(np.column_stack(rotate(*projected.T, -angle)), *half)) > stop
                   for angle in np.linspace(0., error, max(2, math.ceil(abs(error) / .16)))):
                break
        else:
            return False
        self.recovery_attempted = True
        self.detour.clear()
        self.backing_up = True
        self.side_escape = side_escape
        try:
            transform = self.map_transform()
        except TransformException:
            pass
        else:
            self.publish_drive_path(((x, y), rear), (heading, heading), transform)
        if rolling_recovery:
            speed = min(self.driving["reverse"], .08)
            self.recovery_pose = (x, y, heading, travel, min(self.clearances[2], stop),
                                  time.monotonic() + travel / speed + 6.)
            self.send({"type": "status", "text": f"{self.waypoint_title()}: reversing on clear rear clearance."})
            return True
        request = BackUp.Goal()
        request.target.x = -travel
        request.speed = min(self.driving["reverse"], .08)
        request.time_allowance.sec = math.ceil(travel / request.speed + 6.)
        self.goal_request = self.trace_action(self.backup, request)
        self.goal_request.add_done_callback(self.on_goal)
        return True

    def reverse_increases_side_clearance(self):
        _, rear, side = self.clearances
        stop = drive_settings.OBSTACLE_STOP_M
        distances = (.06, .12, .18, .24, .30, .36) if self.is_m20 else (.05, .10, .15)
        minimum_side = .05 if self.is_m20 else .12
        improvement = -.015 if self.is_m20 else .01
        if not minimum_side <= side <= stop or rear <= stop + distances[-1] or time.monotonic() - self.scan_updated_at > .25:
            return False
        for distance in distances:
            _, next_rear, next_side = obstacle_clearances(self.scan_points + [distance, 0.], *robot_profile.half_extents())
            if next_rear <= stop or next_side < side + improvement:
                return False
        return next_side >= stop + .025

    def step_recovery(self):
        x, y, heading, distance, side_at_start, deadline = self.recovery_pose
        px, py, yaw_now = self.odom_pose
        traveled, lateral = rotate(x - px, y - py, -heading)
        turning = math.remainder(yaw_now - heading, 2 * math.pi)
        _, rear, side = self.clearances
        stop = drive_settings.OBSTACLE_STOP_M
        if traveled >= distance - .015:
            self.velocity(Twist())
            self.recovery_pose = None
            self.backing_up = self.side_escape = False
            self.retry_active_waypoint("rear recovery complete; replanning.", clearance_route=True)
        elif (time.monotonic() >= deadline or rear <= stop or side < max(.05, side_at_start - .025)
              or abs(lateral) > .065 or abs(turning) > math.radians(8.)):
            self.velocity(Twist())
            self.finish_route(f"{self.waypoint_title()}: rear recovery stopped; clearance or motion limit reached.")
        else:
            command = Twist()
            command.linear.x = -min(self.driving["reverse"], .08, (distance - traveled) * 1.5)
            self.velocity(command)

    def waypoint_path_heading(self, path):
        start = path.poses[0].pose.position
        sample = path.poses[-1].pose.position
        for pose in path.poses[1:]:
            point = pose.pose.position
            if math.hypot(point.x - start.x, point.y - start.y) >= .40:
                sample = point
                break
        if math.hypot(sample.x - start.x, sample.y - start.y) < .12:
            return None
        return math.atan2(sample.y - start.y, sample.x - start.x) - yaw(self.map_transform().rotation)

    def align_to_waypoint_path(self, path):
        try:
            heading = self.waypoint_path_heading(path)
        except TransformException:
            self.finish_route("SLAM pose unavailable while aligning with the next waypoint.")
            return
        if heading is not None and abs(math.remainder(heading - self.odom_pose[2], 2 * math.pi)) >= math.radians(40.):
            self.start_door_turn(heading)
        else:
            self.start_waypoint_motion()

    def try_straight_waypoint(self, x, y, transform):
        px, py, _ = self.odom_pose
        footprints = self.narrow_footprints if self.narrow else self.surveyed_footprints
        heading = clear_straight_segment((px, py), (x, y), footprints, minimum_length=.025)
        self.trace_event("decision", check="surveyed_straight_line", start=(px, py), end=(x, y),
                         clear_line=heading is not None, heading=heading)
        if heading is None or not self.straight_drive.server_is_ready():
            return False
        self.straight_waypoint = (x, y, heading)
        self.straight_arrived = False
        self.publish_drive_path(((px, py), (x, y)), (heading, heading), transform)
        self.start_door_turn(heading)
        return True

    def try_rounded_waypoint(self, x, y, transform):
        if not self.narrow_controller.server_is_ready():
            return False
        curve = rounded_waypoint(self.odom_pose[:2], (x, y), self.targets[0][:2],
                                 self.surveyed_footprints, self.driving["goal_xy"])
        if curve is None:
            return False
        points, headings = curve
        following = self.targets[0][:2]
        joined_heading = None
        if robot_profile.robot_name() == "m20" and not self.targets[0][3]:
            # Keep Nav2 tracking through the corner when the outgoing leg also fits.
            joined_heading = clear_straight_segment(points[-1], following, self.surveyed_footprints)
        if joined_heading is not None:
            distance = math.dist(points[-1], following)
            tail = np.linspace(points[-1], following, math.ceil(distance / .04) + 1)[1:]
            points = np.vstack((points, tail))
            headings = np.r_[headings, np.full(len(tail), joined_heading)]
        request = FollowPath.Goal()
        request.path = self.publish_drive_path(points, headings, transform)
        request.controller_id = "ContinuousCorner" if joined_heading is not None else "RoundedWaypoint"
        request.goal_checker_id = "door_goal_checker"
        request.progress_checker_id = "waypoint_progress"
        self.rounded_corner = 2 if joined_heading is not None else 1
        self.goal_request = self.trace_action(self.narrow_controller, request)
        self.goal_request.add_done_callback(self.on_goal)
        return True

    def make_drive_path(self, points, headings, transform):
        path = Path()
        path.header.frame_id = "map"
        path.header.stamp = self.get_clock().now().to_msg()
        rotation = yaw(transform.rotation)
        for point, heading in zip(points, headings):
            pose = PoseStamped()
            pose.header = path.header
            mx, my = rotate(*point, rotation)
            pose.pose.position.x = mx + transform.translation.x
            pose.pose.position.y = my + transform.translation.y
            orient(pose.pose.orientation, heading + rotation)
            path.poses.append(pose)
        return path

    def publish_drive_path(self, points, headings, transform):
        path = self.make_drive_path(points, headings, transform)
        self.trace_publish(self.straight_path_pub, path)
        self.show_active_path(path)
        return path

    def follow_rviz_plan(self, original):
        try:
            transform = self.map_transform()
        except TransformException:
            self.start_waypoint_motion()
            return
        angle = -yaw(transform.rotation)
        points = np.asarray([rotate(p.pose.position.x - transform.translation.x,
                                   p.pose.position.y - transform.translation.y, angle) for p in original.poses])
        footprints = self.narrow_footprints if self.narrow else self.surveyed_footprints
        margin = .03 if self.narrow else drive_settings.OBSTACLE_STOP_M + .03
        if not self.path_validity.service_is_ready():
            self.align_to_waypoint_path(original)
            return
        epoch = self.waypoint_goal

        def check_candidate(preserve_corners):
            knots = straighten_route(points, footprints, lateral_margin=margin, preserve_corners=preserve_corners)
            if len(knots) >= len(points):
                self.send_rviz_path(original)
                return
            candidate = self.rviz_segment_path(knots, footprints, margin, transform, round_corners=not preserve_corners)
            if candidate is None:
                self.send_rviz_path(original)
                return
            future = self.trace_service(self.path_validity, IsPathValid.Request(path=candidate), "/is_path_valid")

            def validated(response):
                if self.waypoint_goal is not epoch:
                    return
                result = response.result()
                if result is not None and result.is_valid:
                    self.get_logger().info(f"RViz route validated with {len(knots) - 1} straight segments.")
                    self.send_rviz_path(candidate)
                elif not preserve_corners:
                    check_candidate(True)
                else:
                    self.send_rviz_path(original)

            future.add_done_callback(validated)

        check_candidate(False)

    def rviz_segment_path(self, knots, footprints, margin, transform, *, round_corners):
        sampled, headings = [], []
        start = knots[0]
        for index, end in enumerate(knots[1:], start=1):
            if round_corners and index + 1 < len(knots):
                rounded = rounded_waypoint(start, end, knots[index + 1], footprints, self.driving["goal_xy"],
                                           lateral_margin=margin)
                if rounded is not None:
                    curve, angles = rounded
                    sampled.extend(curve[:-1])
                    headings.extend(angles[:-1])
                    start = curve[-1]
                    continue
            delta = end - start
            length = np.linalg.norm(delta)
            if length < 1e-6:
                continue
            heading = math.atan2(delta[1], delta[0])
            count = max(1, math.ceil(length / .04))
            sampled.extend(np.linspace(start, end, count, endpoint=False))
            headings.extend([heading] * count)
            start = end
        if not sampled:
            return None
        sampled.append(knots[-1])
        headings.append(headings[-1])
        return self.make_drive_path(sampled, headings, transform)

    def send_rviz_path(self, path, *, aligned=False):
        if self.is_m20 and not aligned:
            try:
                heading = self.waypoint_path_heading(path)
            except TransformException:
                self.finish_route("SLAM pose unavailable while aligning with the RViz path.")
                return
            if heading is not None and abs(math.remainder(heading - self.odom_pose[2], 2 * math.pi)) >= math.radians(40.):
                self.rviz_alignment_path = path
                self.send({"type": "status", "text": "Aligning M20 with the next RViz path segment."})
                self.start_door_turn(heading)
                return
        self.waypoint_goal = None
        self.rviz_path_tracking = True
        self.trace_publish(self.straight_path_pub, path)
        self.show_active_path(path)
        controller = "ForwardNarrow" if self.narrow else "FollowPath"
        if self.is_m20 and not self.narrow:
            controller = "M20RvizTrack"
        request = FollowPath.Goal(path=path, controller_id=controller,
                                  goal_checker_id="position_goal_checker", progress_checker_id="waypoint_progress")
        self.goal_request = self.trace_action(self.narrow_controller, request)
        self.goal_request.add_done_callback(self.on_goal)

    def start_waypoint_motion(self):
        goal = self.waypoint_goal
        self.waypoint_goal = None
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        if self.narrow:
            request = ComputePathToPose.Goal()
            request.goal = goal.pose
            request.planner_id = "ForwardNarrow"
            self.goal_request = self.trace_action(self.narrow_planner, request)
            self.goal_request.add_done_callback(self.on_narrow_plan_goal)
        else:
            self.navigator_path_tracking = True
            self.goal_request = self.trace_action(self.action, goal)
            self.goal_request.add_done_callback(self.on_goal)

    def finish_straight_waypoint(self):
        if self.active_heading_required:
            heading = self.active_route_target[2]
            error = math.remainder(heading - self.odom_pose[2], 2 * math.pi)
            if abs(error) > math.radians(self.driving["goal_yaw_deg"]):
                self.start_door_turn(heading)
                return
        self.complete_waypoint()

    def align_at_door(self):
        heading = self.door_alignment_heading
        if self.targets and self.targets[0][4] == "door_exit":
            x, y = self.targets[0][:2]
            px, py, _ = self.odom_pose
            heading = math.atan2(y - py, x - px)
        self.door_entry_position = None
        self.door_handoff_requested = False
        self.door_alignment_heading = None
        self.start_door_turn(heading)

    def start_door_turn(self, heading):
        self.door_turn_target = heading
        self.door_turn_attempts = 0
        self.door_turn_handoff = False
        self.velocity(Twist())
        self.check_door_turn()

    def check_door_turn(self):
        yaw_now = self.odom_pose[2]
        error = math.remainder(self.door_turn_target - yaw_now, 2 * math.pi)
        tolerance = .35 if self.straight_waypoint is not None or self.active_door_stage == "door_entry" else 1.
        if self.m20_waypoint_alignment():
            tolerance = 1.5
        if abs(error) <= math.radians(tolerance):
            self.door_turn_target = None
            if self.straight_waypoint is not None:
                x, y, heading = self.straight_waypoint
                px, py, _ = self.odom_pose
                remaining, _ = rotate(x - px, y - py, -heading)
                speed_limit = drive_settings.MAX_FORWARD_SPEED if self.is_m20 else .65
                self.request_straight_drive(remaining, .35 if self.detour else speed_limit, narrow=self.narrow)
            elif self.rviz_alignment_path is not None:
                path, self.rviz_alignment_path = self.rviz_alignment_path, None
                self.send_rviz_path(path, aligned=True)
            elif self.waypoint_goal is not None:
                self.start_waypoint_motion()
            elif self.door_approach_distance is None:
                self.complete_waypoint()
            else:
                distance = self.door_approach_distance
                self.door_approach_distance = None
                self.door_approach_linear = True
                self.request_straight_drive(distance, .065)
            return
        if self.door_turn_attempts >= 4 or not self.door_spin.server_is_ready():
            self.targets.clear()
            self.door_turn_target = None
            self.door_approach_distance = None
            message = ("Could not align with the next waypoint."
                       if self.waypoint_goal is not None or self.straight_waypoint is not None
                       else "Door rotation could not reach the requested heading.")
            self.finish_route(message)
            return
        self.door_turn_attempts += 1
        self.door_turn_handoff = False
        request = Spin.Goal()
        request.target_yaw = float(error)
        request.time_allowance.sec = (max(12, math.ceil(abs(error) / .12 + 5.))
                                      if self.is_m20 and self.active_door_stage in {"", "door_approach"} else 12)
        self.goal_request = self.trace_action(self.door_spin, request)
        self.goal_request.add_done_callback(self.on_goal)

    def m20_waypoint_alignment(self):
        return (robot_profile.robot_name() == "m20" and not self.active_door_stage
                and not self.active_heading_required)

    def start_door_approach(self):
        px, py, yaw_now = self.odom_pose
        x, y = self.door_entry_position
        distance = math.hypot(x - px, y - py)
        if not .25 <= distance <= 1.2 or not self.straight_drive.server_is_ready():
            return False
        if (robot_profile.robot_name() == "m20" and clear_straight_segment(
            (px, py), (x, y), self.narrow_footprints, minimum_length=.025,
        ) is None):
            return False
        self.door_approach_distance = distance
        self.start_door_turn(math.atan2(y - py, x - px))
        return True

    def drive_through_door(self, x, y, heading):
        if self.odom_pose is None or not self.straight_drive.server_is_ready():
            self.targets.clear()
            self.finish_route("The Nav2 straight-drive action is unavailable.")
            return
        px, py, yaw_now = self.odom_pose
        forward, lateral = rotate(x-px, y-py, -heading)
        error = abs(math.remainder(yaw_now-heading, 2*math.pi))
        if math.hypot(forward, lateral) <= .045:
            self.complete_waypoint()
            return
        if not .03 <= forward <= 4.15 or abs(lateral) > .07 or error > math.radians(4.5):
            self.targets.clear()
            self.finish_route("Door entry alignment is outside tolerance. Straight drive stopped.")
            return
        self.get_logger().info(f"Door transit start: ({px:.3f}, {py:.3f}), heading {yaw_now:.4f}")
        try:
            transform = self.map_transform()
        except TransformException:
            self.finish_route("Door transit stopped: SLAM transform unavailable.")
            return
        self.publish_drive_path(((px, py), (x, y)), (yaw_now, yaw_now), transform)
        if (robot_profile.robot_name() == "m20" and self.door_obstacle_clearances is not None
                and clear_straight_segment((px, py), (x, y), self.narrow_footprints) is not None):
            self.door_exit_deadline = time.monotonic() + 45.
            self.send({"type": "status", "text": "Rolling through the surveyed doorway."})
            return
        self.request_straight_drive(math.hypot(forward, lateral), .10)

    def request_straight_drive(self, distance, speed_limit, narrow=True):
        speed = min(drive_settings.limits(drive_settings.DEFAULTS, narrow)[0], speed_limit)
        request = DriveOnHeading.Goal()
        request.target.x = float(distance)
        request.speed = float(speed)
        request.time_allowance.sec = math.ceil(distance / drive_settings.FIELDS["forward"][2] + 8.)
        self.goal_request = self.trace_action(self.straight_drive, request)
        self.goal_request.add_done_callback(self.on_goal)

    def step_surveyed_door_exit(self):
        x, y, heading = self.active_route_target[:3]
        px, py, angle = self.odom_pose
        forward, lateral = rotate(x - px, y - py, -heading)
        bearing = (heading + math.atan2(lateral, max(.35, forward))
                   if self.is_m20 else math.atan2(y - py, x - px))
        error = math.remainder(bearing - angle, 2 * math.pi)
        yaw_error = math.remainder(heading - angle, 2 * math.pi) if self.is_m20 else error
        clearances = self.door_obstacle_clearances
        self.trace_event("door_geometry", every=.5, sample="exit", stage="exit", forward_m=forward,
                         lateral_m=lateral, heading_error_rad=error, yaw_error_rad=yaw_error, clearances_m=clearances)
        if abs(forward) <= .04 and abs(lateral) <= .06:
            self.door_exit_deadline = None
            self.velocity(Twist())
            self.complete_waypoint()
            return

        # A small heading drift at the corridor end can be corrected while
        # rolling if the remaining segment still fits the scanned footprint.
        correcting_exit = (
            self.is_m20 and .04 < forward <= .30 and abs(lateral) <= .06
            and math.radians(3.) < abs(yaw_error) <= math.radians(6.)
            and clearances is not None and min(clearances) > drive_settings.OBSTACLE_STOP_M
            and clear_straight_segment((px, py), (x, y), self.narrow_footprints,
                                       minimum_length=.04) is not None
        )
        if time.monotonic() >= self.door_exit_deadline:
            reason = "exit time limit"
        elif clearances is None:
            reason = "obstacle scan unavailable"
        elif forward <= 0. or abs(lateral) > .06:
            reason = "outside the surveyed exit line"
        elif abs(yaw_error) > math.radians(3.) and not correcting_exit:
            reason = "heading outside the safe correction range"
        else:
            command = Twist()
            command.linear.x = min(.07 if correcting_exit else .10,
                                   drive_settings.limits(self.driving, True)[0], forward)
            angular_limit = .10 if correcting_exit else .04
            command.angular.z = max(-angular_limit, min(angular_limit, 2. * error))
            if correcting_exit:
                self.trace_event("door_exit_heading_correction", every=.5,
                                 forward_m=forward, yaw_error_rad=yaw_error)
            self.velocity(command)
            return

        self.velocity(Twist())
        self.finish_route(f"Door transit stopped: {reason}.")

    def step_m20_runup(self):
        x, y, heading, deadline = self.m20_runup
        px, py, angle = self.odom_pose
        remaining, lateral = rotate(x - px, y - py, -heading)
        self.trace_event("door_geometry", every=.5, sample="approach", stage="approach", forward_m=remaining,
                         lateral_m=lateral, heading_error_rad=math.remainder(heading - angle, 2 * math.pi))
        if math.hypot(x - px, y - py) <= .08 or self.can_handoff_door_approach():
            self.velocity(Twist())
            self.m20_runup = None
            self.complete_waypoint()
            return
        if time.monotonic() >= deadline or remaining < -.08 or abs(lateral) > .40:
            self.velocity(Twist())
            self.m20_runup = None
            self.retry_active_waypoint("direct approach did not reach the entrance; planning a forward path.")
            return
        correction = float(np.clip(math.atan2(lateral, max(.40, remaining)), -.32, .32))
        error = math.remainder(heading + correction - angle, 2 * math.pi)
        command = Twist()
        command.angular.z = float(np.clip(2.3 * error, -.25, .25))
        if abs(error) <= math.radians(14.):
            command.linear.x = min(.24, max(.04, .7 * remaining))
        self.velocity(command)

    def step_m20_entry(self):
        x, y = self.door_entry_position
        px, py, angle = self.odom_pose
        heading = self.door_alignment_heading
        forward, lateral = rotate(x - px, y - py, -heading)
        staged = -.18 <= forward <= .11 and abs(lateral) <= .065
        target = heading if staged else math.atan2(y - py, x - px)
        error = math.remainder(target - angle, 2 * math.pi)
        self.trace_event("door_geometry", every=.5, sample="entry", stage="entry", forward_m=forward,
                         lateral_m=lateral, heading_error_rad=error, aligned_window=staged,
                         clearances_m=self.door_obstacle_clearances)
        if staged and abs(error) <= math.radians(2.5):
            self.m20_entry_deadline = None
            self.door_entry_position = self.door_alignment_heading = None
            self.velocity(Twist())
            self.complete_waypoint()
        elif time.monotonic() >= self.m20_entry_deadline or (forward <= 0. and not staged):
            self.m20_entry_deadline = None
            self.velocity(Twist())
            self.finish_route("M20 could not safely reach the door alignment zone.")
        elif self.door_obstacle_clearances is None:
            # The first telemetry after entering narrow mode may still use the normal scan.
            self.velocity(Twist())
        else:
            command = Twist()
            if not staged and abs(error) < math.radians(20.):
                command.linear.x = min(.085, max(.025, .8 * (forward - .075)))
            command.angular.z = float(np.clip(2.4 * error, -.20, .20))
            self.velocity(command)

    def on_narrow_plan_goal(self, future):
        handle = future.result()
        if future is not self.goal_request:
            if handle.accepted:
                self.cancel_action(handle, "planner_request_superseded")
            return
        self.goal_request = None
        if not handle.accepted:
            self.narrow_plan_failed()
            return
        self.narrow_plan_handle = handle
        handle.get_result_async().add_done_callback(lambda result: self.on_narrow_path(handle, result))

    def on_narrow_path(self, handle, future):
        if handle is not self.narrow_plan_handle:
            return
        self.narrow_plan_handle = None
        result = future.result()
        self.trace_action_result(handle, result)
        if result.status != GoalStatus.STATUS_SUCCEEDED or not result.result.path.poses:
            if self.rviz_goal and not self.active_door_stage and self.waypoint_goal is not None:
                if self.rviz_seed_path is None:
                    self.start_waypoint_motion()
                else:
                    self.follow_rviz_plan(self.rviz_seed_path)
                return
            self.narrow_plan_failed(getattr(result.result, "error_msg", ""))
            return
        path = result.result.path
        if self.waypoint_goal is not None:
            if self.rviz_goal and not self.active_door_stage and len(path.poses) >= 2:
                if self.rviz_seed_path is None and not self.rviz_replanned:
                    self.plan_rviz_arrival(path)
                else:
                    self.follow_rviz_plan(path)
            else:
                self.align_to_waypoint_path(path)
            return
        self.door_plan_retry = None
        self.show_active_path(path)
        request = FollowPath.Goal()
        request.path = path
        aligning = self.active_door_stage in {"door_entry", "door_approach"}
        request.controller_id = "DoorAlign" if aligning else "ForwardNarrow"
        if aligning:
            request.goal_checker_id = "door_goal_checker"
        else:
            request.goal_checker_id = ("general_goal_checker" if self.active_heading_required and not self.rviz_goal
                                       else "position_goal_checker")
        request.progress_checker_id = "progress_checker" if aligning else "waypoint_progress"
        self.goal_request = self.trace_action(self.narrow_controller, request)
        self.goal_request.add_done_callback(self.on_goal)

    def plan_rviz_arrival(self, path):
        """Enter the goal along the free route and keep the requested yaw for the final spin."""
        self.rviz_seed_path = path
        end = path.poses[-1].pose.position
        start = path.poses[0].pose.position
        for pose in reversed(path.poses[:-1]):
            point = pose.pose.position
            if math.hypot(end.x - point.x, end.y - point.y) >= .65:
                start = point
                break
        request = ComputePathToPose.Goal()
        request.goal = self.waypoint_goal.pose
        orient(request.goal.pose.orientation, math.atan2(end.y - start.y, end.x - start.x))
        request.planner_id = "ForwardNarrow" if self.narrow else "RvizClearance"
        self.goal_request = self.trace_action(self.narrow_planner, request)
        self.goal_request.add_done_callback(self.on_narrow_plan_goal)

    def narrow_plan_failed(self, detail=""):
        if self.door_plan_retry is not None:
            request, headings = self.door_plan_retry
            heading = next(headings, None)
            if heading is not None:
                orient(request.goal.pose.orientation, heading)
                self.goal_request = self.trace_action(self.narrow_planner, request)
                self.goal_request.add_done_callback(self.on_narrow_plan_goal)
                return
            self.door_plan_retry = None
        if self.try_back_out():
            return
        self.targets.clear()
        if self.active_door_stage == "door_entry":
            detail = "Nav2 could not reach the door alignment point. Check the approach in the 2D map."
        self.finish_route(f"{self.waypoint_title()}: {detail or 'no forward path.'}")

    def on_goal(self, future):
        canceled = future is not self.goal_request
        handle = future.result()
        if canceled:
            if handle.accepted:
                self.cancel_action(handle, "motion_request_superseded")
            return
        self.goal_request = None
        if not handle.accepted:
            self.targets.clear()
            self.finish_route("Nav2 rejected the waypoint.")
            return
        self.goal_handle = handle
        if self.is_m20 and self.active_door_stage == "door_approach":
            message = ("Aligning to the forward approach to the doorway." if self.door_turn_target is not None
                       else "Driving forward to the doorway staging point.")
        elif self.active_door_stage:
            message = "Door transit in progress."
        elif self.backing_up:
            message = f"Backing out after checking rear clearance before waypoint {self.waypoint_number}."
        elif self.waypoint_goal is not None or (
            self.straight_waypoint is not None and self.door_turn_target is not None
        ):
            message = f"Rotating in place before waypoint {self.waypoint_number}."
        elif self.straight_waypoint is not None:
            message = f"Driving straight to waypoint {self.waypoint_number}."
        elif self.rounded_corner:
            message = f"Following straight line and rounded corner at waypoint {self.waypoint_number}."
        elif self.rviz_path_tracking:
            message = f"Following the traversable route to RViz waypoint {self.waypoint_number}."
        elif self.door_turn_target is not None and self.active_heading_required:
            message = f"Aligning to the requested heading at waypoint {self.waypoint_number}."
        else:
            message = f"Nav2 driving to waypoint {self.waypoint_number}."
        self.send({"type": "status", "text": message})
        handle.get_result_async().add_done_callback(lambda result: self.on_result(handle, result))

    def on_result(self, handle, future):
        if handle is not self.goal_handle:
            return
        self.goal_handle = None
        result = future.result()
        self.trace_action_result(handle, result)
        self.navigator_path_tracking = False
        self.door_approach_linear = False
        if self.rviz_path_tracking:
            self.rviz_path_tracking = False
            if result.status == GoalStatus.STATUS_SUCCEEDED:
                self.finish_straight_waypoint()
            else:
                simplify_retry = not self.rviz_replanned
                self.rviz_replanned = True
                self.retry_active_waypoint("route tracking interrupted; replanning around obstacles.",
                                           clearance_route=simplify_retry)
            return
        if self.rounded_corner:
            rounded_count, self.rounded_corner = self.rounded_corner, False
            if result.status == GoalStatus.STATUS_SUCCEEDED:
                self.complete_waypoint()
                if rounded_count == 2:
                    # The same action reached the next waypoint, so skip its separate alignment.
                    self.targets.pop(0)
                    self.complete_waypoint()
            else:
                reason = result.result.error_msg or f"Nav2 error {result.result.error_code}"
                self.retry_active_waypoint(f"rounded path blocked ({reason}); replanning.")
            return
        if (self.active_door_stage == "door_exit" and self.door_obstacle_clearances is not None
                and result.result.error_code == DriveOnHeading.Result.COLLISION_AHEAD):
            x, y, _ = self.active_route_target[:3]
            px, py, angle = self.odom_pose
            heading = clear_straight_segment((px, py), (x, y), self.narrow_footprints)
            if (heading is not None and abs(math.remainder(angle - heading, 2 * math.pi)) <= math.radians(2.)
                    and min(self.door_obstacle_clearances) > drive_settings.OBSTACLE_STOP_M):
                self.door_exit_deadline = time.monotonic() + 35.
                self.send({"type": "status", "text": "Continuing through the surveyed doorway with simulator collision checks."})
                return
        if self.backing_up:
            self.backing_up = False
            side_escape, self.side_escape = self.side_escape, False
            if result.status == GoalStatus.STATUS_SUCCEEDED:
                self.retry_active_waypoint("rear recovery complete; replanning.", clearance_route=side_escape)
            else:
                reason = result.result.error_msg or f"Nav2 error {result.result.error_code}"
                self.finish_route(f"{self.waypoint_title()}: rear recovery stopped ({reason}).")
            return
        if self.door_turn_target is not None:
            straight_aligned = self.straight_waypoint is not None and abs(math.remainder(
                self.door_turn_target - self.odom_pose[2], 2 * math.pi
            )) <= math.radians(.35)
            if result.status == GoalStatus.STATUS_SUCCEEDED or self.door_turn_handoff or straight_aligned:
                self.send({"type": "velocity", "linear": 0., "angular": 0.})
                self.door_turn_check_at = time.monotonic() + .35
                return
            self.door_turn_target = None
            self.door_approach_distance = None
            if self.waypoint_goal is not None or self.straight_waypoint is not None:
                self.straight_waypoint = self.waypoint_goal = None
                if self.detour:
                    self.retry_active_waypoint("detour turn blocked; replanning forward from the current pose.")
                    return
                if not self.try_back_out():
                    self.finish_route(f"{self.waypoint_title()}: rotation blocked or incomplete.")
                return
        if self.straight_waypoint is not None:
            self.straight_waypoint = None
            arrived, self.straight_arrived = self.straight_arrived, False
            blocked, self.straight_blocked = self.straight_blocked, False
            code = getattr(result.result, "error_code", 0)
            if not arrived and (blocked or code == DriveOnHeading.Result.COLLISION_AHEAD):
                use_detour = not self.detour and self.try_obstacle_detour()
                if not use_detour:
                    self.detour.clear()
                    self.retry_active_waypoint("obstacle ahead; planning a detour.")
            elif arrived or result.status == GoalStatus.STATUS_SUCCEEDED:
                if self.detour:
                    self.detour.pop(0)
                    if self.detour:
                        self.continue_detour()
                    else:
                        self.finish_straight_waypoint()
                else:
                    self.finish_straight_waypoint()
            elif not self.try_back_out():
                self.finish_route(f"{self.waypoint_title()}: straight drive stopped (Nav2 error {code}).")
            return
        if self.can_handoff_door_approach():
            self.complete_waypoint()
            return
        if self.in_door_entry_zone():
            self.align_at_door()
            return
        if result.status == GoalStatus.STATUS_SUCCEEDED:
            if self.active_door_stage == "door_entry" and self.door_alignment_heading is not None:
                self.targets.clear()
                self.finish_route("Door approach ended outside the centerline tolerance.")
            elif self.rviz_goal and not self.active_door_stage:
                self.finish_straight_waypoint()
            else:
                self.complete_waypoint()
        else:
            detail = getattr(result.result, "error_msg", "")
            code = getattr(result.result, "error_code", 0)
            recovery_codes = (FollowPath.Result.FAILED_TO_MAKE_PROGRESS, FollowPath.Result.PATIENCE_EXCEEDED)
            if self.is_m20:
                recovery_codes += (FollowPath.Result.NO_VALID_CONTROL,)
            if code in recovery_codes and self.try_back_out():
                return
            self.targets.clear()
            if self.active_door_stage == "door_entry" and self.door_alignment_heading is None:
                detail = detail or "Door rotation stopped before alignment."
            elif self.active_door_stage == "door_entry" and code in (
                FollowPath.Result.NO_VALID_CONTROL, FollowPath.Result.PATIENCE_EXCEEDED,
            ):
                detail = "Door approach blocked before reaching the alignment zone."
            elif code == FollowPath.Result.FAILED_TO_MAKE_PROGRESS:
                detail = "Nav2 stopped because the robot could not make progress."
            message = detail or (f"Nav2 stopped (error {code})." if code else "Nav2 stopped before the waypoint.")
            self.get_logger().warning(message)
            self.finish_route(f"{self.waypoint_title()}: {message}")

    def complete_waypoint(self):
        if self.is_m20 and not self.active_door_stage and self.active_route_target is not None:
            error = math.dist(self.odom_pose[:2], self.active_route_target[:2])
            if error > self.driving["goal_xy"]:
                self.trace_event("goal_position_outside_tolerance", error_m=error,
                                 tolerance_m=self.driving["goal_xy"], retry=self.goal_position_retried)
                if self.goal_position_retried:
                    self.finish_route(f"{self.waypoint_title()}: stopped {error:.2f} m from the goal.")
                    return
                self.goal_position_retried = True
                self.retry_active_waypoint("goal position outside tolerance; replanning once.",
                                           clearance_route=True)
                return
        self.trace_event("stage_completed", index=self.route_index, stage=self.active_door_stage or "waypoint",
                         target=self.active_route_target, pose=self.odom_pose)
        self.route_index += 1
        self.send({"type": "route_progress", "id": self.last_id, "next_index": self.route_index})
        if self.targets:
            if not self.active_door_stage:
                self.send({"type": "status", "text": f"Reached waypoint {self.waypoint_number}."})
                self.waypoint_number = next(self.waypoint_labels, self.waypoint_number + 1)
            self.defer_goal = True
        else:
            self.finish_route("Nav2 reached all waypoints.", ok=True)

    def finish_route(self, message, ok=False):
        self.trace_event("route_result", ok=ok, text=message, index=self.route_index, pose=self.odom_pose)
        self.m20_runup = None
        self.recovery_pose = None
        self.m20_entry_deadline = None
        self.rviz_seed_path = None
        self.rviz_alignment_path = None
        self.navigator_path_tracking = False
        self.side_escape = False
        self.rviz_path_tracking = False
        self.rounded_corner = self.straight_arrived = False
        self.door_exit_deadline = None
        self.targets.clear()
        self.waypoint_goal = None
        self.straight_waypoint = None
        self.straight_blocked = False
        self.active_route_target = None
        self.backing_up = False
        self.detour.clear()
        self.send({"type": "route_result", "id": self.last_id, "ok": ok, "text": message})
        self.trace_route = None

    def cancel(self):
        self.m20_runup = None
        self.recovery_pose = None
        self.m20_entry_deadline = None
        self.rviz_seed_path = None
        self.rviz_alignment_path = None
        self.navigator_path_tracking = False
        self.show_active_path(Path())
        self.side_escape = False
        self.rviz_path_tracking = False
        self.rounded_corner = self.straight_arrived = False
        self.door_exit_deadline = None
        self.waypoint_goal = None
        self.straight_waypoint = None
        self.straight_blocked = False
        self.active_route_target = None
        self.backing_up = False
        self.detour.clear()
        self.door_surveyed_lane = None
        self.door_turn_target = None
        self.door_turn_check_at = None
        self.door_turn_handoff = False
        self.door_approach_distance = None
        self.door_approach_linear = False
        self.door_plan_retry = None
        self.door_alignment_heading = None
        self.door_entry_position = None
        self.door_handoff_requested = False
        if self.narrow_plan_handle is not None:
            self.cancel_action(self.narrow_plan_handle, "route_canceled_or_replaced")
            self.narrow_plan_handle = None
        self.targets.clear()
        self.defer_goal = False
        self.goal_request = None
        if self.goal_handle is not None:
            self.cancel_action(self.goal_handle, "route_canceled_or_replaced")
            self.goal_handle = None

    def receive(self):
        while True:
            try:
                data, _ = self.link.recvfrom(65535)
            except BlockingIOError:
                return
            except ConnectionResetError:
                continue
            message = json.loads(data)
            kind = message["type"]
            if kind == "line_camera_image":
                direction = message["direction"]
                publisher = self.camera_images.get(direction)
                if publisher is not None:
                    image = Image()
                    image.header.frame_id = f"m20_{direction}_camera_optical_frame"
                    image.header.stamp.sec, image.header.stamp.nanosec = divmod(message["stamp_ns"], 1_000_000_000)
                    image.width, image.height = message["width"], message["height"]
                    image.encoding = "rgb8"
                    image.step = image.width * 3
                    pixels = zlib.decompress(base64.b64decode(message["rgb"]))
                    if len(pixels) == image.height * image.step:
                        image.data = array("B", pixels)
                        self.trace_publish(publisher, image, {"width": image.width, "height": image.height,
                                                             "encoding": image.encoding}, every=1.)
                continue
            if kind == "line_tape":
                path = Path()
                path.header.frame_id = "odom"
                path.header.stamp = self.get_clock().now().to_msg()
                for x, y in message["points"]:
                    point = PoseStamped()
                    point.header = path.header
                    point.pose.position.x, point.pose.position.y = float(x), float(y)
                    point.pose.orientation.w = 1.
                    path.poses.append(point)
                self.trace_publish(self.line_tape_pub, path, {"points": len(path.poses)}, every=1.)
                continue
            if kind == "telemetry":
                if "drive_settings" in message:
                    self.driving = drive_settings.validate(message["drive_settings"])
                edits = message.get("obstacle_edits", [[], []])
                edits_changed = edits != self.obstacle_edits
                if edits_changed:
                    removed, added = obstacle_edit_masks(self.mesh_obstacles.shape, *edits)
                    self.cleared_additions |= self.previous_additions & ~added
                    self.previous_additions = added
                    self.edited_walls = (self.mesh_obstacles & ~removed) | added
                    self.cleared_obstacles = removed | self.cleared_additions
                    self.obstacle_edits = edits
                self.telemetry(message)
                if edits_changed:
                    self.send_map()
            elif kind == "cancel":
                self.trace_event("route_canceled", reason="simulator requested cancellation")
                self.cancel()
                self.trace_route = None
            elif kind == "mode":
                self.narrow = bool(message["narrow"])
                self.publish_mode()
            elif kind == "reset":
                request = message["id"]
                if request == self.reset_id:
                    if self.reset_result is not None:
                        self.send(self.reset_result)
                    continue
                self.cancel()
                self.trace_route = None
                self.trace_event("slam_reset_requested", request_id=request)
                self.reset_id = request
                self.reset_result = None
                if not self.reset_client.service_is_ready():
                    self.finish_reset(request, False)
                    continue
                future = self.trace_service(self.reset_client, Reset.Request(), "/slam_toolbox/reset")
                future.add_done_callback(lambda result, request=request: self.on_reset(request, result))
            elif kind == "goals":
                request = message["id"]
                self.send({"type": "ack", "id": request})
                if request == self.last_id:
                    continue
                self.last_id = request
                self.trace_route = request
                self.trace_event("route_received", source="rviz" if message.get("rviz_goal") else "simulator",
                                 goals_odom=message["poses"], start_index=message.get("start_index", 0),
                                 narrow=message.get("narrow"), settings=message.get("drive_settings"))
                if self.navigator_startup_failed and not self.navigator_ready:
                    self.finish_route("Nav2 activation failed. See nav2.log.")
                    continue
                if self.map is None:
                    self.finish_route("Waiting for the SLAM map.")
                    continue
                self.cancel()
                self.route_narrow = bool(message.get("narrow", False))
                self.rviz_goal = bool(message.get("rviz_goal", False))
                self.route_index = message.get("start_index", 0)
                if "drive_settings" in message:
                    self.driving = drive_settings.validate(message["drive_settings"])
                poses = message["poses"]
                completed = sum(len(pose) < 5 or not pose[4]
                                for pose in poses[:self.route_index])
                labels = message.get("waypoint_labels")
                self.waypoint_labels = iter(labels[completed:] if labels else [])
                self.waypoint_number = next(self.waypoint_labels, completed + 1)
                self.targets = poses[self.route_index:]
                lane_mask = np.zeros_like(self.mesh_floor)
                world_x = (ORIGIN[0] + (np.arange(lane_mask.shape[0]) + .5) * SIZE)[:, None]
                world_y = (ORIGIN[1] + (np.arange(lane_mask.shape[1]) + .5) * SIZE)[None, :]
                for entry, exit in zip(poses, poses[1:]):
                    if len(entry) < 5 or entry[4] != "door_entry" or len(exit) < 5 or exit[4] != "door_exit":
                        continue
                    along, lateral = rotate(world_x - entry[0], world_y - entry[1], -entry[2])
                    length = math.hypot(exit[0] - entry[0], exit[1] - entry[1])
                    lane_mask |= (along >= -1.05) & (along <= length + .55) & (abs(lateral) <= .62)
                if lane_mask.any():
                    self.door_surveyed_lane = lane_mask
                    self.send_map()
                self.defer_goal = True
                if not self.navigator_ready:
                    self.send({"type": "status", "text": "Waiting for Nav2 activation."})
                self.publish_mode()

    def on_reset(self, request, result):
        try:
            ok = result.result().result == Reset.Response.RESULT_SUCCESS
        except Exception as error:
            self.get_logger().error(f"SLAM reset failed: {error}")
            ok = False
        self.finish_reset(request, ok)

    def finish_reset(self, request, ok):
        if request != self.reset_id:
            return
        if ok:
            self.map = None
            self.wall_map_logged = False
            # Replace the latched costmap source while SLAM is starting a fresh map.
            empty = OccupancyGrid()
            empty.header.frame_id = "map"
            empty.header.stamp = self.get_clock().now().to_msg()
            empty.info.resolution = SIZE
            empty.info.width = empty.info.height = 1
            empty.info.origin.orientation.w = 1.
            empty.data = [-1]
            self.trace_publish(self.nav_map_pub, empty, {"width": 1, "height": 1, "reason": "SLAM reset"})
        self.reset_result = {"type": "reset_result", "id": request, "ok": ok}
        self.send(self.reset_result)

    def on_map(self, message):
        self.trace_event("topic_received", topic="/map", every=1., sample="/map", message_type="OccupancyGrid",
                         data={"frame": message.header.frame_id, "width": message.info.width,
                               "height": message.info.height, "resolution_m": message.info.resolution})
        self.map = message

    def on_controller_path(self, path):
        self.trace_event("topic_received", topic="/received_global_plan", every=.5, sample="/received_global_plan",
                         message_type="Path", data=ros_values(path))
        if self.navigator_path_tracking and self.active_route_target is not None:
            self.show_active_path(path)

    def show_active_path(self, path):
        display = Path()
        display.header.frame_id = "odom"
        display.header.stamp = self.get_clock().now().to_msg()
        translation = (0., 0.)
        angle = 0.
        if path.poses and path.header.frame_id == "map":
            try:
                tf = self.map_transform()
            except TransformException:
                return
            translation = (tf.translation.x, tf.translation.y)
            angle = -yaw(tf.rotation)
        elif path.poses and path.header.frame_id != "odom":
            return
        points = []
        for source in path.poses:
            pose = PoseStamped(header=display.header)
            p = source.pose.position
            point = rotate(p.x - translation[0], p.y - translation[1], angle)
            pose.pose.position.x, pose.pose.position.y = point
            orient(pose.pose.orientation, yaw(source.pose.orientation) + angle)
            display.poses.append(pose)
            points.append(point)
        self.trace_publish(self.active_path_pub, display, every=.25)
        self.send({"type": "path", "id": self.last_id, "points": points})
        self.active_path_geometry = None
        if len(points) >= 2:
            coords = np.asarray(points)
            lengths = np.linalg.norm(np.diff(coords, axis=0), axis=1)
            coords = coords[np.r_[True, lengths > 1e-6]]
            if len(coords) >= 2:
                offsets = np.r_[0., np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
                self.active_path_geometry = (coords, offsets)

    def straight_heading_command(self):
        """Use a moving 30 cm reference on straight sections without stopping at intermediate points."""
        points, offsets = self.active_path_geometry
        x, y, angle = self.odom_pose
        xy = np.array((x, y))
        segments = np.diff(points, axis=0)
        lengths = np.diff(offsets)
        projected = np.clip(np.sum((xy - points[:-1]) * segments, axis=1) / lengths**2, 0., 1.)
        nearest = int(np.argmin(np.linalg.norm(points[:-1] + projected[:, None] * segments - xy, axis=1)))
        distance = offsets[nearest] + projected[nearest] * lengths[nearest]
        end = min(offsets[-1], distance + 2 * STRAIGHT_LOOKAHEAD_M)
        if end - distance < .18:
            return None
        start = max(0., distance - .15)
        distances = (start, distance + STRAIGHT_LOOKAHEAD_M, end)
        anchor, reference, ahead = np.column_stack([
            np.interp(distances, offsets, points[:, axis]) for axis in range(2)
        ])
        delta = ahead - anchor
        heading = math.atan2(delta[1], delta[0])
        error = math.remainder(heading - angle, 2 * math.pi)
        normal = np.array((-math.sin(heading), math.cos(heading)))
        lateral = (xy - anchor) @ normal
        interior = points[(offsets > start) & (offsets < end)]
        samples = np.vstack((interior, reference))
        if abs(error) > .22 or abs(lateral) > .12 or np.max(abs((samples - anchor) @ normal)) > .025:
            return None
        if abs(error) < .008 and abs(lateral) < .015:
            return 0.
        correction = 1.8 * error - .45 * math.atan2(lateral, STRAIGHT_LOOKAHEAD_M)
        return max(-.22, min(.22, correction))

    def send_map(self):
        if self.map is None:
            return
        try:
            transform = self.map_transform()
        except TransformException:
            return
        info = self.map.info
        if not info.width or not info.height:
            return
        live_grid = np.asarray(self.map.data, dtype=np.int8).reshape(info.height, info.width)
        cleared = self.cleared_obstacles
        if self.door_surveyed_lane is not None:
            cleared = self.door_surveyed_lane if cleared is None else cleared | self.door_surveyed_lane
        grid, nav_origin, walls = merge_navigation_map(
            live_grid,
            info.resolution,
            (info.origin.position.x, info.origin.position.y, yaw(info.origin.orientation)),
            (transform.translation.x, transform.translation.y, yaw(transform.rotation)),
            self.mesh_floor, self.edited_walls, self.prior_bounds, cleared,
        )
        nav_map = OccupancyGrid()
        nav_map.header = self.map.header
        nav_map.info.resolution = info.resolution
        nav_map.info.origin.orientation = info.origin.orientation
        nav_map.info.origin.position.x, nav_map.info.origin.position.y = nav_origin
        nav_map.info.height, nav_map.info.width = grid.shape
        nav_map.data = array("b", grid.tobytes())
        self.trace_publish(self.nav_map_pub, nav_map, {"width": nav_map.info.width, "height": nav_map.info.height, "resolution_m": info.resolution, "surveyed_wall_cells": walls}, every=1.)
        if walls and not self.wall_map_logged:
            self.get_logger().info(f"Published {walls} mesh obstacle cells to Nav2 on /s20/nav_map")
            self.wall_map_logged = True
        # Sample SLAM's map in simulator odom coordinates so clicks match the 3D scan.
        x, y = np.meshgrid(np.linspace(-23, 22, 330), np.linspace(29.6, -40, 510))
        tx, ty = rotate(x, y, yaw(transform.rotation))
        tx += transform.translation.x - nav_origin[0]
        ty += transform.translation.y - nav_origin[1]
        tx, ty = rotate(tx, ty, -yaw(info.origin.orientation))
        ix, iy = np.floor(tx/info.resolution).astype(int), np.floor(ty/info.resolution).astype(int)
        canvas = np.zeros(ix.shape, dtype=np.uint8)
        valid = (ix >= 0) & (iy >= 0) & (ix < grid.shape[1]) & (iy < grid.shape[0])
        values = grid[iy[valid], ix[valid]]
        canvas[valid] = np.where(values < 0, 0, np.where(values >= 50, 2, 1))
        data = base64.b64encode(zlib.compress(canvas.tobytes())).decode()
        self.send({"type": "map", "data": data})


def main():
    rclpy.init()
    node = NavigationBridge()
    print("ROS 2 simulator bridge ready", flush=True)
    try:
        rclpy.spin(node)
    finally:
        node.trace.close()
        if node.lidar_link is not None:
            node.lidar_link.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

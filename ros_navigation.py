"""Publish simulator telemetry to ROS 2 and run ordered Nav2 actions."""
import base64
from array import array
import json
import math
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
from sensor_msgs.msg import LaserScan
from slam_toolbox.srv import Reset
from std_msgs.msg import String
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformException, TransformListener

from plan_route import ORIGIN, SIZE, clear_straight_segment, obstacle_edit_masks, rounded_waypoint, straighten_route
import drive_settings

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
        self.link = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.link.bind(BRIDGE)
        self.link.setblocking(False)
        self.scan_pub = self.create_publisher(LaserScan, "scan", qos_profile_sensor_data)
        self.mapping_scan_pub = self.create_publisher(LaserScan, "/s20/slam_scan", qos_profile_sensor_data)
        self.odom_pub = self.create_publisher(Odometry, "odom", 10)
        self.nav_map_pub = self.create_publisher(
            OccupancyGrid, "/s20/nav_map", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.tf_pub = TransformBroadcaster(self)
        self.static_pub = StaticTransformBroadcaster(self)
        laser = TransformStamped()
        laser.header.stamp = self.get_clock().now().to_msg()
        laser.header.frame_id, laser.child_frame_id = "base_link", "laser"
        laser.transform.translation.z = 0.35
        laser.transform.rotation.w = 1.0
        self.static_pub.sendTransform(laser)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.action = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.narrow_planner = ActionClient(self, ComputePathToPose, "compute_path_to_pose")
        self.narrow_controller = ActionClient(self, FollowPath, "follow_path")
        self.straight_drive = ActionClient(self, DriveOnHeading, "drive_on_heading")
        self.backup = ActionClient(self, BackUp, "backup")
        self.door_spin = ActionClient(self, Spin, "spin")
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
        self.rviz_replanned = False
        self.rviz_path_tracking = False
        self.navigator_path_tracking = False
        self.active_path_geometry = None
        self.path_validity = self.create_client(IsPathValid, "is_path_valid")
        self.active_route_target = None
        self.recovery_attempted = False
        self.backing_up = False
        self.side_escape = False
        self.straight_blocked = False
        self.detour = []
        self.scan_points = np.empty((0, 2))
        self.scan_updated_at = -math.inf
        self.clearances = (math.inf, math.inf, math.inf)
        self.door_obstacle_clearances = None
        self.door_surveyed_lane = None
        self.door_exit_deadline = None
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
        self.create_subscription(Twist, "cmd_vel", self.velocity, 10)
        self.create_subscription(TwistStamped, "cmd_vel_stamped", lambda msg: self.velocity(msg.twist), 10)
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
        self.surveyed_footprints = np.load(FilePath(__file__).with_name("oriented.npy"))
        self.narrow_footprints = np.load(FilePath(__file__).with_name("oriented_narrow.npy"))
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

    def send(self, message):
        payload = json.dumps(message, separators=(",", ":")).encode()
        if len(payload) <= 65000:
            self.link.sendto(payload, SIM)

    def velocity(self, msg):
        linear = msg.linear.x if self.active_door_stage in {
            "door_entry", "door_exit", "door_approach",
        } else max(0., msg.linear.x)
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
        door_passage = self.active_door_stage in {"door_approach", "door_entry", "door_exit"}
        clearances = self.clearances
        if door_passage and self.door_obstacle_clearances is not None:
            # The simulator and Nav2 still check the full robot footprint against the doorway.
            clearances = self.door_obstacle_clearances
        if self.backing_up and self.side_escape and self.reverse_increases_side_clearance():
            clearances = (*clearances[:2], math.inf)
        following_line = self.rviz_path_tracking or self.straight_waypoint is not None
        if (following_line and self.active_path_geometry is not None and self.door_turn_target is None
                and linear > .05 and abs(angular) <= .35 and min(clearances) > .45):
            correction = self.straight_heading_command()
            if correction is not None:
                angular = correction
        linear, angular = limit_obstacle_velocity(linear, angular, clearances)
        self.send({"type": "velocity", "linear": linear, "angular": angular,
                   "turn_heading": self.door_turn_target})

    def publish_mode(self):
        if self.defer_goal and self.targets:
            target = self.targets[0]
            self.narrow = self.route_narrow or (len(target) > 4 and target[4] in {
                "door_entry", "door_exit", "door_approach",
            })
        self.planner_selector.publish(String(data="Narrow" if self.narrow else "GridBased"))
        limit = SpeedLimit()
        limit.header.stamp = self.get_clock().now().to_msg()
        limit.speed_limit = drive_settings.limits(self.driving, self.narrow)[0]
        if self.rounded_corner:
            limit.speed_limit = min(limit.speed_limit, .40)
        limit.percentage = False
        self.speed_limit.publish(limit)
        if self.narrow != self.applied_narrow and not self.mode_futures:
            if not all(client.services_are_ready() for client in self.costmaps):
                return
            footprint = ("[[0.4825,0.3187],[0.4825,-0.3187],[-0.4825,-0.3187],[-0.4825,0.3187]]"
                         if self.narrow else "[[0.52,0.35],[0.52,-0.35],[-0.52,-0.35],[-0.52,0.35]]")
            inflation = drive_settings.NARROW_INFLATION if self.narrow else drive_settings.CORRIDOR_INFLATION
            footprint_parameter = Parameter("footprint", value=footprint)
            self.mode_futures = [
                self.costmaps[0].set_parameters([footprint_parameter] + [
                    Parameter(name, value=value) for name, value in inflation.items()
                ]),
                self.costmaps[1].set_parameters([footprint_parameter]),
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
        target = (self.driving["goal_xy"],
                  math.radians(self.driving["goal_yaw_deg"]) if required else math.pi)
        if stage_name in {"door_entry", "door_approach"}:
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
            self.tolerance_future = self.goal_checker.set_parameters([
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
            self.state_future = self.navigator_state.call_async(GetState.Request())
        if (not self.navigator_ready and self.navigator_startup is None and self.map is not None
                and self.buffer.can_transform("odom", "base_link", Time())
                and self.navigator_lifecycle.service_is_ready()):
            self.navigator_startup = self.navigator_lifecycle.call_async(
                ManageLifecycleNodes.Request(command=ManageLifecycleNodes.Request.STARTUP)
            )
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
            if abs(error) <= math.radians(threshold):
                self.door_turn_handoff = True
                self.goal_handle.cancel_goal_async()
        if self.door_turn_check_at is not None and time.monotonic() >= self.door_turn_check_at:
            self.door_turn_check_at = None
            self.check_door_turn()
        stamp = self.get_clock().now().to_msg()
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
        self.odom_pub.publish(odom)
        scan = LaserScan()
        scan.header.stamp, scan.header.frame_id = stamp, "laser"
        scan.angle_min, scan.angle_increment = -math.pi, 2*math.pi/240
        scan.angle_max = scan.angle_min + 239*scan.angle_increment
        scan.scan_time = .1
        scan.range_min, scan.range_max = .06, 7.
        scan.ranges = [max(.06, float(r)) if r else float("inf") for r in message["ranges"]]
        self.scan_pub.publish(scan)
        if "mapping_ranges" in message:
            scan.ranges = [max(.06, float(r)) if r else float("inf") for r in message["mapping_ranges"]]
        self.mapping_scan_pub.publish(scan)
        ranges = np.asarray(message["ranges"])
        angles = -math.pi + np.flatnonzero(ranges > 0.) * (2 * math.pi / 240)
        self.scan_points = ranges[ranges > 0., None] * np.column_stack((np.cos(angles), np.sin(angles)))
        self.scan_updated_at = time.monotonic()
        half_length, half_width = (.4825, .3187) if self.applied_narrow else (.52, .35)
        self.clearances = obstacle_clearances(self.scan_points, half_length, half_width)
        self.door_obstacle_clearances = None
        if "door_obstacle_ranges" in message:
            added = np.asarray(message["door_obstacle_ranges"])
            hits = np.flatnonzero(added > 0.)
            angles = -math.pi + hits * (2 * math.pi / 240)
            points = added[hits, None] * np.column_stack((np.cos(angles), np.sin(angles)))
            self.door_obstacle_clearances = obstacle_clearances(points, half_length, half_width)
        if self.door_exit_deadline is not None:
            self.step_surveyed_door_exit()
        if (self.straight_waypoint is not None and self.door_turn_target is None
                and self.goal_handle is not None and not (self.straight_blocked or self.straight_arrived)):
            gx, gy, heading = self.straight_waypoint
            remaining, lateral = rotate(gx - x, gy - y, -heading)
            if remaining <= .04 and abs(lateral) <= .08:
                self.straight_arrived = True
                self.velocity(Twist())
                self.goal_handle.cancel_goal_async()
            elif self.clearances[0] <= min(remaining + .04, drive_settings.OBSTACLE_STOP_M):
                self.straight_blocked = True
                self.send({"type": "velocity", "linear": 0., "angular": 0.})
                self.goal_handle.cancel_goal_async()
        if (self.goal_handle is not None and not self.door_handoff_requested
                and not self.door_approach_linear and self.in_door_entry_zone()):
            self.door_handoff_requested = True
            self.goal_handle.cancel_goal_async()

    def in_door_entry_zone(self):
        if self.door_entry_position is None or self.odom_pose is None:
            return False
        px, py, yaw_now = self.odom_pose
        x, y = self.door_entry_position
        along, lateral = rotate(px - x, py - y, -self.door_alignment_heading)
        yaw_error = abs(math.remainder(yaw_now - self.door_alignment_heading, 2 * math.pi))
        return -.12 <= along <= .05 and abs(lateral) <= .018 and yaw_error <= math.radians(95.)

    def map_transform(self):
        return self.buffer.lookup_transform("map", "odom", Time()).transform

    def rviz_pose(self, frame, pose, kind):
        try:
            transform = self.buffer.lookup_transform("odom", frame, Time()).transform
        except TransformException:
            self.send({"type": "status", "text": "RViz pose ignored: a transform to odom is unavailable."})
            return
        rotation = yaw(transform.rotation)
        x, y = rotate(pose.position.x, pose.position.y, rotation)
        values = (x + transform.translation.x, y + transform.translation.y,
                  math.remainder(yaw(pose.orientation) + rotation, 2 * math.pi))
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
        if not retry:
            self.recovery_attempted = False
            self.rviz_replanned = False
            self.detour.clear()
        x, y, heading, *flags = self.active_route_target
        explicit = bool(flags and flags[0])
        self.active_heading_required = explicit
        self.active_door_stage = flags[1] if len(flags) > 1 else ""
        rviz_position_goal = self.rviz_goal and not self.active_door_stage
        self.rviz_seed_path = None
        approach_heading = heading
        if (self.rviz_goal and not self.active_door_stage and not self.narrow and not retry
                and self.reverse_increases_side_clearance() and self.try_back_out()):
            return
        if not retry and not self.active_door_stage and self.odom_pose is not None and (self.rviz_goal or not self.narrow):
            if (not explicit and self.targets and not any(self.targets[0][4:5])
                    and self.try_rounded_waypoint(x, y, transform)):
                return
            if math.dist(self.odom_pose[:2], (x, y)) <= min(.08, self.driving["goal_xy"]):
                self.finish_straight_waypoint()
                return
            if self.try_straight_waypoint(x, y, transform):
                return
        if self.active_door_stage == "door_exit":
            self.drive_through_door(x, y, heading)
            return
        if self.active_door_stage == "door_entry":
            self.door_alignment_heading = heading
            self.door_entry_position = (x, y)
            self.get_logger().info(f"Door staging point: ({x:.3f}, {y:.3f}), heading {heading:.3f}")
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
        if rviz_position_goal and self.odom_pose is not None:
            px, py, _ = self.odom_pose
            approach_heading = math.atan2(y - py, x - px)
        rotation = yaw(transform.rotation)
        x, y = rotate(x, y, rotation)
        goal = NavigateToPose.Goal()
        if self.narrow:
            goal.behavior_tree = str(FilePath(__file__).with_name("navigate_narrow.xml"))
        elif explicit and not rviz_position_goal:
            goal.behavior_tree = str(FilePath(__file__).parent / ".ros-config" / "navigate_with_heading.xml")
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
        if self.active_door_stage in {"", "door_runup"} and self.odom_pose is not None:
            self.waypoint_goal = goal
            request = ComputePathToPose.Goal()
            request.goal = goal.pose
            request.planner_id = "GridBased"
            self.goal_request = self.narrow_planner.send_goal_async(request)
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
            self.goal_request = self.narrow_planner.send_goal_async(request)
            self.goal_request.add_done_callback(self.on_narrow_plan_goal)
            return
        self.navigator_path_tracking = True
        self.goal_request = self.action.send_goal_async(goal)
        self.goal_request.add_done_callback(self.on_goal)

    def obstacle_in_strip(self, reach, reverse=False):
        longitudinal = self.scan_points[:, 0] * (-1 if reverse else 1)
        return bool(np.any((longitudinal >= 0.) & (longitudinal <= reach)
                           & (abs(self.scan_points[:, 1]) <= .39)))

    def retry_active_waypoint(self, message, *, clearance_route=False):
        self.detour.clear()
        self.send({"type": "status", "text": f"Waypoint {self.waypoint_number}: {message}"})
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
                self.send({"type": "status", "text": f"Waypoint {self.waypoint_number}: obstacle ahead; planning a detour."})
                self.continue_detour()
                return True
        return False

    def detour_is_clear(self, points, obstacles):
        for start, end in zip(points, points[1:]):
            heading = clear_straight_segment(start, end, self.surveyed_footprints)
            if heading is None:
                return False
            dx, dy = (obstacles - start).T
            forward, lateral = rotate(dx, dy, -heading)
            length = np.linalg.norm(end - start)
            if np.any((forward >= -.53) & (forward <= length + .53) & (abs(lateral) <= .39)):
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
                or self.odom_pose is None or not self.backup.server_is_ready()
                or time.monotonic() - self.scan_updated_at > .5):
            return False
        x, y, heading = self.odom_pose
        travel = .36
        rear = (x - travel * math.cos(heading), y - travel * math.sin(heading))
        if (self.obstacle_in_strip(.52 + travel + .12, reverse=True)
                or clear_straight_segment((x, y), rear, self.surveyed_footprints) is None):
            return False
        self.recovery_attempted = True
        self.detour.clear()
        self.backing_up = True
        self.side_escape = self.rviz_goal and not self.narrow and self.reverse_increases_side_clearance()
        try:
            transform = self.map_transform()
        except TransformException:
            pass
        else:
            self.publish_drive_path(((x, y), rear), (heading, heading), transform)
        request = BackUp.Goal()
        request.target.x = -travel
        request.speed = min(self.driving["reverse"], .08)
        request.time_allowance.sec = math.ceil(travel / request.speed + 6.)
        self.goal_request = self.backup.send_goal_async(request)
        self.goal_request.add_done_callback(self.on_goal)
        return True

    def reverse_increases_side_clearance(self):
        _, rear, side = self.clearances
        stop = drive_settings.OBSTACLE_STOP_M
        if not .12 <= side <= stop or rear <= stop + .15 or time.monotonic() - self.scan_updated_at > .25:
            return False
        for distance in (.05, .10, .15):
            _, next_rear, next_side = obstacle_clearances(self.scan_points + [distance, 0.], .52, .35)
            if next_rear <= stop or next_side < side + .01:
                return False
        return next_side >= stop + .025

    def align_to_waypoint_path(self, path):
        start = path.poses[0].pose.position
        sample = path.poses[-1].pose.position
        for pose in path.poses[1:]:
            point = pose.pose.position
            if math.hypot(point.x - start.x, point.y - start.y) >= .40:
                sample = point
                break
        if math.hypot(sample.x - start.x, sample.y - start.y) < .12:
            self.start_waypoint_motion()
            return
        try:
            rotation = yaw(self.map_transform().rotation)
        except TransformException:
            self.finish_route("SLAM pose unavailable while aligning with the next waypoint.")
            return
        heading = math.atan2(sample.y - start.y, sample.x - start.x) - rotation
        error = abs(math.remainder(heading - self.odom_pose[2], 2 * math.pi))
        if error >= math.radians(40.):
            self.start_door_turn(heading)
        else:
            self.start_waypoint_motion()

    def try_straight_waypoint(self, x, y, transform):
        px, py, _ = self.odom_pose
        footprints = self.narrow_footprints if self.narrow else self.surveyed_footprints
        heading = clear_straight_segment((px, py), (x, y), footprints, minimum_length=.025)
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
        request = FollowPath.Goal()
        request.path = self.publish_drive_path(points, headings, transform)
        request.controller_id = "RoundedWaypoint"
        request.goal_checker_id = "door_goal_checker"
        request.progress_checker_id = "waypoint_progress"
        self.rounded_corner = True
        self.goal_request = self.narrow_controller.send_goal_async(request)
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
        self.straight_path_pub.publish(path)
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
            future = self.path_validity.call_async(IsPathValid.Request(path=candidate))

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

    def send_rviz_path(self, path):
        self.waypoint_goal = None
        self.rviz_path_tracking = True
        self.straight_path_pub.publish(path)
        self.show_active_path(path)
        controller = "ForwardNarrow" if self.narrow else "FollowPath"
        request = FollowPath.Goal(path=path, controller_id=controller,
                                  goal_checker_id="position_goal_checker", progress_checker_id="waypoint_progress")
        self.goal_request = self.narrow_controller.send_goal_async(request)
        self.goal_request.add_done_callback(self.on_goal)

    def start_waypoint_motion(self):
        goal = self.waypoint_goal
        self.waypoint_goal = None
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        if self.narrow:
            request = ComputePathToPose.Goal()
            request.goal = goal.pose
            request.planner_id = "ForwardNarrow"
            self.goal_request = self.narrow_planner.send_goal_async(request)
            self.goal_request.add_done_callback(self.on_narrow_plan_goal)
        else:
            self.navigator_path_tracking = True
            self.goal_request = self.action.send_goal_async(goal)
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
        if abs(error) <= math.radians(tolerance):
            self.door_turn_target = None
            if self.straight_waypoint is not None:
                x, y, heading = self.straight_waypoint
                px, py, _ = self.odom_pose
                remaining, _ = rotate(x - px, y - py, -heading)
                self.request_straight_drive(remaining, .35 if self.detour else .65, narrow=self.narrow)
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
        request.time_allowance.sec = 12
        self.goal_request = self.door_spin.send_goal_async(request)
        self.goal_request.add_done_callback(self.on_goal)

    def start_door_approach(self):
        px, py, yaw_now = self.odom_pose
        x, y = self.door_entry_position
        distance = math.hypot(x - px, y - py)
        if not .25 <= distance <= 1.2 or not self.straight_drive.server_is_ready():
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
        self.request_straight_drive(math.hypot(forward, lateral), .10)

    def request_straight_drive(self, distance, speed_limit, narrow=True):
        speed = min(drive_settings.limits(self.driving, narrow)[0], speed_limit)
        request = DriveOnHeading.Goal()
        request.target.x = float(distance)
        request.speed = float(speed)
        request.time_allowance.sec = math.ceil(distance / speed + 8.)
        self.goal_request = self.straight_drive.send_goal_async(request)
        self.goal_request.add_done_callback(self.on_goal)

    def step_surveyed_door_exit(self):
        x, y, heading = self.active_route_target[:3]
        px, py, angle = self.odom_pose
        forward, lateral = rotate(x - px, y - py, -heading)
        error = math.remainder(math.atan2(y - py, x - px) - angle, 2 * math.pi)
        clearances = self.door_obstacle_clearances
        if abs(forward) <= .04 and abs(lateral) <= .06:
            self.door_exit_deadline = None
            self.velocity(Twist())
            self.complete_waypoint()
        elif (time.monotonic() >= self.door_exit_deadline or forward <= 0. or abs(lateral) > .06
              or abs(error) > math.radians(3.) or clearances is None):
            self.velocity(Twist())
            self.finish_route("Door transit stopped: could not complete the surveyed straight segment.")
        else:
            command = Twist()
            command.linear.x = min(.10, drive_settings.limits(self.driving, True)[0], forward)
            command.angular.z = max(-.04, min(.04, 2. * error))
            self.velocity(command)

    def on_narrow_plan_goal(self, future):
        handle = future.result()
        if future is not self.goal_request:
            if handle.accepted:
                handle.cancel_goal_async()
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
        self.goal_request = self.narrow_controller.send_goal_async(request)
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
        self.goal_request = self.narrow_planner.send_goal_async(request)
        self.goal_request.add_done_callback(self.on_narrow_plan_goal)

    def narrow_plan_failed(self, detail=""):
        if self.door_plan_retry is not None:
            request, headings = self.door_plan_retry
            heading = next(headings, None)
            if heading is not None:
                orient(request.goal.pose.orientation, heading)
                self.goal_request = self.narrow_planner.send_goal_async(request)
                self.goal_request.add_done_callback(self.on_narrow_plan_goal)
                return
            self.door_plan_retry = None
        if self.try_back_out():
            return
        self.targets.clear()
        if self.active_door_stage == "door_entry":
            detail = "Nav2 could not reach the door alignment point. Check the approach in the 2D map."
        self.finish_route(f"Waypoint {self.waypoint_number}: {detail or 'no forward path.'}")

    def on_goal(self, future):
        canceled = future is not self.goal_request
        handle = future.result()
        if canceled:
            if handle.accepted:
                handle.cancel_goal_async()
            return
        self.goal_request = None
        if not handle.accepted:
            self.targets.clear()
            self.finish_route("Nav2 rejected the waypoint.")
            return
        self.goal_handle = handle
        if self.backing_up:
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
        elif self.active_door_stage == "door_entry" and self.door_alignment_heading is None:
            message = "Rotating in place to align with the doorway."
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
            self.rounded_corner = False
            if result.status == GoalStatus.STATUS_SUCCEEDED:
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
                self.finish_route(f"Waypoint {self.waypoint_number}: rear recovery stopped ({reason}).")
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
                    self.finish_route(f"Waypoint {self.waypoint_number}: rotation blocked or incomplete.")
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
                self.finish_route(f"Waypoint {self.waypoint_number}: straight drive stopped (Nav2 error {code}).")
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
            if code in (FollowPath.Result.FAILED_TO_MAKE_PROGRESS, FollowPath.Result.PATIENCE_EXCEEDED) and self.try_back_out():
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
            self.finish_route(f"Waypoint {self.waypoint_number}: {message}")

    def complete_waypoint(self):
        self.route_index += 1
        self.send({"type": "route_progress", "id": self.last_id, "next_index": self.route_index})
        if self.targets:
            if self.active_door_stage not in {"door_approach", "door_runup"}:
                self.send({"type": "status", "text": f"Reached waypoint {self.waypoint_number}."})
                self.waypoint_number = next(self.waypoint_labels, self.waypoint_number + 1)
            self.defer_goal = True
        else:
            self.finish_route("Nav2 reached all waypoints.", ok=True)

    def finish_route(self, message, ok=False):
        self.rviz_seed_path = None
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

    def cancel(self):
        self.rviz_seed_path = None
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
            self.narrow_plan_handle.cancel_goal_async()
            self.narrow_plan_handle = None
        self.targets.clear()
        self.defer_goal = False
        self.goal_request = None
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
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
                self.cancel()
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
                self.reset_id = request
                self.reset_result = None
                if not self.reset_client.service_is_ready():
                    self.finish_reset(request, False)
                    continue
                future = self.reset_client.call_async(Reset.Request())
                future.add_done_callback(lambda result, request=request: self.on_reset(request, result))
            elif kind == "goals":
                request = message["id"]
                self.send({"type": "ack", "id": request})
                if request == self.last_id:
                    continue
                self.last_id = request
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
                completed = sum(len(pose) < 5 or pose[4] not in {"door_approach", "door_runup"}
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
            self.nav_map_pub.publish(empty)
        self.reset_result = {"type": "reset_result", "id": request, "ok": ok}
        self.send(self.reset_result)

    def on_map(self, message):
        self.map = message

    def on_controller_path(self, path):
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
        self.active_path_pub.publish(display)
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
        self.nav_map_pub.publish(nav_map)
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
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

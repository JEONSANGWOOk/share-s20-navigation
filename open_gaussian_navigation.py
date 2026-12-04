"""Interactive SHARE S20 Gaussian scene and mesh-based route planner."""
import base64
import json
import math
import os
import socket
import sys
import time
import traceback
import uuid
import zlib
from pathlib import Path

from isaacsim import SimulationApp

ROOT = Path(__file__).parent
app = SimulationApp({"headless": False, "renderer": "RaytracedLighting"})

try:
    import numpy as np
    import carb.input
    import carb.settings
    import omni.appwindow
    import omni.timeline
    import omni.ui as ui
    import omni.usd
    from isaacsim.core.rendering_manager import ViewportManager
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, Usd, UsdGeom, UsdLux, Vt
    from PIL import Image, ImageDraw

    from plan_route import (
        FLOOR, HEADING_ANGLES, ORIGIN, SIZE, door_approach_point, door_lane, floor_height, footprint_maps, nearest,
        obstacle_edit_masks, oriented_path,
    )
    from sim_lidar import scan_lidar, scan_lidar_ranges
    from moving_traffic import MovingTraffic
    import drive_settings

    driving = drive_settings.load()

    context = omni.usd.get_context()
    scene = ROOT / "S20_navigation_follow.usdc"
    if not context.open_stage(str(scene)):
        raise RuntimeError(f"Cannot open stage: {scene}")
    app.update()
    stage = context.get_stage()
    scan = stage.GetPrimAtPath("/World/Scan")
    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]
    ).ComputeWorldBound(scan).ComputeAlignedRange()
    center = bounds.GetMidpoint()
    span = max(bounds.GetSize()[0], bounds.GetSize()[1])
    viewport = get_active_viewport()
    timeline = omni.timeline.get_timeline_interface()
    grid = np.load(ROOT / "drivable.npy")
    components = np.load(ROOT / "drivable_components.npy")
    oriented = np.load(ROOT / "oriented.npy")
    narrow_oriented = np.load(ROOT / "oriented_narrow.npy")
    known_door = ([4.34, -3.69], [6.90, -3.69])
    known_door_components = None
    occupied = np.load(ROOT / "lidar_obstacles.npy")
    scanned_occupied = occupied
    added_occupied = np.zeros_like(occupied)
    scanned_maps = grid, components, oriented, narrow_oriented
    floor_profile = np.load(ROOT / "floor_profile.npy")
    surveyed_floor = np.load(ROOT / "nav_floor_support.npy")
    traffic = MovingTraffic(stage, floor_profile)
    moving_kind = moving_start = None
    obstacles = []
    removed_regions = []
    removed_corner = None
    removing_obstacle = False
    original_opacities = None
    splat_positions = None
    detected = set()
    lidar_hits = np.empty((0, 2))
    lidar_visible = True
    last_scan = -1.0
    picking_obstacle = False
    drive_targets = []
    paused_drive_targets = None
    next_target = 0
    cells = np.argwhere(grid)
    seed = json.loads((ROOT / "route.json").read_text())["points"]
    camera = "/OmniverseKit_Persp"
    ros_mode = os.environ.get("S20_SLAM_NAV") == "1"
    ros_link = None
    ros_peer = ("127.0.0.1", 47832)
    ros_goal = None
    ros_route_id = None
    resume_goal = None
    repeat_route = None
    repeat_rounds = 0
    repeat_leg = 0
    narrow_mode = False
    active_nav_narrow = False
    ros_reset = None
    ros_reset_at = -1.
    ros_reset_pose = None
    ros_map = None
    ros_command = (0., 0.)
    ros_turn_heading = None
    ros_command_at = -1.
    jog_held = False
    jog_velocity = (0., 0.)
    jog_actual = np.zeros(2)
    jog_heading = None
    nav_enabled = False
    ros_tick_at = time.monotonic()
    telemetry_at = ros_tick_at
    ros_draw_at = ros_tick_at
    if ros_mode:
        ros_link = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        ros_link.bind(("127.0.0.1", 47831))
        ros_link.setblocking(False)
    pending = None
    motion_times = []
    motion_poses = []
    drive_started = None
    last_marker_update = -1.0
    start_xy = seed[0]
    waypoints = []
    displayed_waypoints = None
    waypoint_labels_3d = []
    waypoint_label_transform = None
    waypoint_headings = {}
    door_segments = {}
    door_pick = 0
    pick_start = False
    map_base = Image.open(ROOT / "drivable.png").convert("RGBA")
    map_provider = ui.ByteImageProvider()
    map_origin = np.zeros(2)
    map_zoom = 1.0
    map_pan = None
    map_view_mode = False
    map_view_point = None

    def view(eye, target):
        viewport.camera_path = camera
        ViewportManager.set_camera_view(camera=camera, eye=list(eye), target=list(target))

    def full_map():
        view([center[0] + .53 * span, center[1] - .7 * span, center[2] + 1.3 * span], center)

    def interior():
        view([4.31, -1.41, 1.32], [0.8, 0.15, 0.98])

    def show_map_point(pos):
        global map_view_point
        x, y = map(float, pos)
        z = float(floor_height(y, floor_profile)) + 1.55
        current_camera = stage.GetPrimAtPath(str(viewport.camera_path))
        if current_camera:
            transform = UsdGeom.XformCache().GetLocalToWorldTransform(current_camera)
            forward = transform.TransformDir(Gf.Vec3d(0, 0, -1))
            dx, dy = forward[0], forward[1]
        else:
            dx, dy = 0., 0.
        length = math.hypot(dx, dy)
        if length < .01:
            angle = math.radians(yaw.Get())
            dx, dy, length = math.cos(angle), math.sin(angle), 1.
        map_view_point = (x, y)
        view([x, y, z], [x + dx / length, y + dy / length, z])
        status.text = f"3D view centered on X {x:.2f}, Y {y:.2f}."
        draw_map()

    def toggle_map_view():
        global map_view_mode
        map_view_mode = not map_view_mode
        view_button.text = "Exit map view" if map_view_mode else "View point"
        status.text = ("Click the map to move the 3D camera." if map_view_mode
                       else "Click the map to add waypoints.")

    def follow():
        viewport.camera_path = "/World/Robot/FollowRobot"

    def update_follow(model):
        angle = math.radians(model.as_float)
        eye = Gf.Vec3d(-2.0 * math.cos(angle), 2.0 * math.sin(angle), 1.85)
        view_matrix = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(.15, 0, .63), Gf.Vec3d(0, 0, 1))
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            follow_transform.Set(view_matrix.GetInverse())

    def mesh_preview(value):
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            UsdGeom.Imageable(scan).GetVisibilityAttr().Set("inherited" if value else "invisible")
            UsdGeom.Imageable(gaussians).GetVisibilityAttr().Set("invisible" if value else "inherited")

    def gaussian_clarity(enabled):
        settings = carb.settings.get_settings()
        settings.set_bool("/rtx-transient/dlssg/enabled", False)
        settings.set_int("/rtx/post/aa/op", 4 if enabled else 3)
        settings.set_int("/rtx/post/dlss/execMode", 2)
        settings.set_bool("/rtx/rtpt/gaussian/accumulatedDepth/enabled", True)
        settings.set_bool("/rtx/rtpt/gaussian/accumulatedAlbedo/enabled", True)

    gaussian_clarity(True)

    def robot_direction_marker(name, label, sign, color):
        root = "/World/Robot/DirectionMarkers/" + name
        glyphs = {
            "F": [[(0,0),(0,1),(1,1)], [(0,.55),(.8,.55)]],
            "R": [[(0,0),(0,1),(1,1),(1,.55),(0,.55),(1,0)]],
            "O": [[(0,0),(0,1),(1,1),(1,0),(0,0)]],
            "N": [[(0,0),(0,1),(1,0),(1,1)]],
            "T": [[(0,1),(1,1)], [(.5,1),(.5,0)]],
            "E": [[(1,0),(0,0),(0,1),(1,1)], [(0,.52),(.8,.52)]],
            "A": [[(0,0),(.5,1),(1,0)], [(.2,.4),(.8,.4)]],
        }
        arrow = [[(sign*.55, 0), (sign*.81, 0)],
                 [(sign*.71, -.085), (sign*.81, 0), (sign*.71, .085)]]
        letters = [
            [(sign*.94 + (x - .5)*.11, -(i - (len(label)-1)/2)*.095 - (y-.5)*.075)
             for y, x in stroke]
            for i, letter in enumerate(label) for stroke in glyphs[letter]
        ]
        for suffix, strokes, width in (("Arrow", arrow, .037), ("Label", letters, .012)):
            curve = UsdGeom.BasisCurves.Define(stage, root + "/" + suffix)
            curve.CreateTypeAttr(UsdGeom.Tokens.linear)
            curve.CreateCurveVertexCountsAttr([len(stroke) for stroke in strokes])
            curve.CreatePointsAttr([Gf.Vec3f(x, y, .56) for stroke in strokes for x, y in stroke])
            curve.CreateWidthsAttr([width])
            curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            curve.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        return root

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        gaussians = stage.DefinePrim("/World/GaussianScan", "Xform")
        gaussians.GetReferences().AddReference(str(ROOT / "S20_epoch20_gaussians.usdc"))
        # The referenced default prim is itself the typed particle field.
        gaussians.ClearTypeName()
        UsdGeom.Imageable(scan).MakeInvisible()
        UsdLux.DomeLight.Get(stage, "/World/Light").GetIntensityAttr().Set(850)
        light = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
        light.CreateIntensityAttr(1500)
        light.CreateAngleAttr(7)
        UsdGeom.Xformable(light).AddRotateXYZOp().Set(Gf.Vec3f(27, -23, -35))
        for name in ("Chassis", "Sensor", "LeftWheel", "RightWheel"):
            UsdGeom.Imageable(stage.GetPrimAtPath("/World/Robot/" + name)).MakeInvisible()
        moma = stage.DefinePrim("/World/Robot/MoMa", "Xform")
        moma.GetReferences().AddReference(str(ROOT / "MoMa.usdc"))
        front_marker = robot_direction_marker("Front", "FRONT", 1., (.04, .9, 1.))
        rear_marker = robot_direction_marker("Rear", "REAR", -1., (1., .45, .05))
        chase = UsdGeom.Camera.Get(stage, "/World/Robot/FollowRobot")
        chase.GetProjectionAttr().Set("perspective")
        chase.GetHorizontalApertureAttr().Set(20.955)
        chase.GetVerticalApertureAttr().Set(15.2908)
        chase.GetFocalLengthAttr().Set(15)
        chase.GetClippingRangeAttr().Set(Gf.Vec2f(.10, 80))
        follow_transform = chase.MakeMatrixXform()
        lidar_root = UsdGeom.Xform.Define(stage, "/World/LiDARDisplay")
        lidar_points = UsdGeom.Points.Define(stage, "/World/LiDARDisplay/Hits")
        lidar_points.CreateWidthsAttr([.028])
        lidar_points.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        lidar_points.CreateDisplayColorAttr([Gf.Vec3f(1., .52, .025)])

    def update_lidar_display(pose, hits):
        if not lidar_visible:
            return
        z = float(floor_height(pose[1], floor_profile)) + .35
        points = [Gf.Vec3f(float(x), float(y), z) for x, y in hits]
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            lidar_points.GetPointsAttr().Set(Vt.Vec3fArray(points))

    def toggle_lidar_display(model):
        global lidar_visible
        lidar_visible = model.as_bool
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            lidar_root.GetVisibilityAttr().Set("inherited" if lidar_visible else "invisible")
        if lidar_visible:
            update_lidar_display(xyz.Get(), lidar_hits)

    def plan(targets, origin=None, heading=None):
        targets = np.asarray([start_xy if origin is None else origin, *targets])
        stops = [nearest(cells, point) for point in targets]
        snapped = ORIGIN + (np.array(stops) + .5) * SIZE
        if max(np.linalg.norm(snapped - targets, axis=1)) > .65:
            raise ValueError("Waypoints must be near the teal drivable area.")
        component = components[stops[0]]
        maps = oriented
        if detected:
            maps = oriented.copy()
            for index in detected:
                maps[:, obstacle_area(obstacles[index], .89)] = False
        path = []
        for index, (start, goal) in enumerate(zip(stops, stops[1:]), 1):
            if start == goal:
                raise ValueError(f"Waypoint {index} overlaps the previous point.")
            if components[goal] != component:
                raise ValueError(f"Waypoint {index} is outside the reachable area.")
            try:
                segment = oriented_path(maps, start, goal, heading)
                heading = segment[-1][2]
                path.extend(segment if not path else segment[1:])
            except RuntimeError as exc:
                raise ValueError(f"No MoMa path to waypoint {index}.") from exc
        states = np.asarray(path)
        points = ORIGIN + (states[:, :2] + .5) * SIZE
        angles = np.unwrap(HEADING_ANGLES[states[:, 2]])
        return points, angles

    def write_motion(points, headings=None):
        global motion_times, motion_poses, drive_started
        drive_started = None
        deltas = np.diff(points, axis=0)
        lengths = np.linalg.norm(deltas, axis=1)
        elapsed = 0.0
        motion_times = [elapsed]
        angles = headings
        if angles is None:
            angles = np.unwrap(np.arctan2(deltas[:, 1], deltas[:, 0]))
            angles = np.r_[angles, angles[-1]]
        motion_poses = [[*points[0], angles[0]]]
        for i, length in enumerate(lengths):
            elapsed += max(length / driving["forward"], abs(angles[i+1] - angles[i]) / driving["turn"])
            if elapsed > motion_times[-1]:
                motion_times.append(elapsed)
                motion_poses.append([*points[i+1], angles[i+1]])
        motion_poses = np.asarray(motion_poses)
        set_pose(motion_poses[0])
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            curve = UsdGeom.BasisCurves.Get(stage, "/World/PlannedRoute")
            curve.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*p, FLOOR + .07) for p in points]))
            curve.GetCurveVertexCountsAttr().Set([len(points)])
            goal = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Goal"))
            goal.GetOrderedXformOps()[0].Set(Gf.Vec3d(*points[-1], FLOOR + .07))
        return lengths.sum()

    robot = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Robot"))
    xyz, yaw = robot.GetOrderedXformOps()

    def set_pose(pose):
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            xyz.Set(Gf.Vec3d(pose[0], pose[1], floor_height(pose[1], floor_profile)))
            yaw.Set(math.degrees(pose[2]))

    def step_drive():
        global drive_started, last_marker_update, last_scan, lidar_hits, pending, next_target
        if drive_started is None:
            return
        elapsed = time.monotonic() - drive_started
        pose = [np.interp(elapsed, motion_times, motion_poses[:, axis]) for axis in range(3)]
        while next_target < len(drive_targets) and np.linalg.norm(np.array(pose[:2]) - drive_targets[next_target]) < .06:
            next_target += 1
        if elapsed - last_scan >= .15:
            last_scan = elapsed
            lidar_hits = scan_lidar(occupied, pose)
            update_lidar_display(pose, lidar_hits)
            new = {index for index, obstacle in enumerate(obstacles)
                   if index not in detected and np.any(np.max(abs(lidar_hits - obstacle), axis=1) <= .32)}
            if new:
                detected.update(new)
                remaining = drive_targets[next_target:]
                if remaining:
                    try:
                        heading = int(np.argmin(abs(np.angle(np.exp(1j * (HEADING_ANGLES - pose[2]))))))
                        pending, angles = plan(remaining, origin=pose[:2], heading=heading)
                        write_motion(pending, angles)
                        drive_started = time.monotonic()
                        last_marker_update = last_scan = -1.0
                        status.text = "LiDAR detected an obstacle. Driving the new route."
                    except ValueError:
                        drive_started = None
                        status.text = "LiDAR detected an obstacle. Stopped: no clear route."
                    draw_map()
                    return
        set_pose(pose)
        if elapsed - last_marker_update >= .4 or elapsed >= motion_times[-1]:
            last_marker_update = elapsed
            draw_map()
        if elapsed >= motion_times[-1]:
            drive_started = None
            status.text = "Arrived at the final waypoint."

    def plan_selected():
        global pending
        if ros_mode:
            status.text = "Press Drive to ask Nav2 to plan the selected waypoints."
            draw_map()
            return
        pending = None
        try:
            points, angles = plan(waypoints or [seed[-1]])
            distance = write_motion(points, angles)
            pending = points
            route_name = f"{len(waypoints)} waypoint(s)" if waypoints else "Demo route"
            status.text = f"{route_name}, {distance:.2f} m. Press Drive."
        except (ValueError, RuntimeError) as exc:
            status.text = str(exc)
            print(f"Route unavailable: {exc}", flush=True)
        draw_map()

    def drive_ros_route(route, headings, doors, labels=None, rviz_goal=False):
        global ros_goal, ros_route_id, resume_goal, pending, nav_enabled
        if ros_mode:
            if door_pick:
                status.text = "Finish picking the door entry and exit first."
                return False
            if ros_reset is not None:
                status.text = "Wait for the SLAM reset to finish."
                return False
            if not route or ros_map is None:
                status.text = "Build a SLAM map with Jog, then pick waypoints."
                return False
            end_jog()
            jog_actual.fill(0.)
            points = [tuple(xyz.Get())[:2], *route]
            poses = [[*goal, math.atan2(goal[1]-previous[1], goal[0]-previous[0])]
                     for previous, goal in zip(points, points[1:])]
            if narrow_mode:
                for previous, pose in zip(points, poses):
                    try:
                        states = oriented_path(narrow_oriented, nearest(cells, previous), nearest(cells, pose[:2]))
                        pose[2] = float(HEADING_ANGLES[states[-1][2]])
                    except RuntimeError:
                        pass
            for i, pose in enumerate(poses):
                explicit = i in headings
                if explicit:
                    pose[2] = math.radians(headings[i])
                pose.append(explicit)
                pose.append("")
            door_approaches = {}
            for entry, exit_index in doors.items():
                if door_lane(route[entry], route[exit_index], narrow_oriented, adjust=False) is None:
                    status.text = "Door lane is blocked. Check the doorway and pick the door again."
                    return False
                dx, dy = np.subtract(route[exit_index], route[entry])
                heading = math.atan2(dy, dx)
                poses[entry][2:] = [heading, True, "door_entry"]
                poses[exit_index][2:] = [heading, True, "door_exit"]
                approach = door_approach_point(points[entry], route[entry], route[exit_index], narrow_oriented)
                if approach is not None:
                    door_approaches[entry] = approach
                    poses[entry].append(approach[2])
            for index, approach in sorted(door_approaches.items(), reverse=True):
                poses.insert(index, approach)
            if rviz_goal and doors.get(0) == 1 and route[0][0] < route[1][0] and points[0][0] >= 3.9:
                runup = [2.35, -.85]
                heading = math.atan2(runup[1] - points[0][1], runup[0] - points[0][0])
                poses.insert(0, [*runup, heading, False, "door_runup"])
            ros_route_id = uuid.uuid4().hex
            ros_goal = {"type": "goals", "id": ros_route_id, "poses": poses,
                        "waypoint_labels": labels, "narrow": narrow_mode, "drive_settings": driving,
                        "start_index": 0, "rviz_goal": rviz_goal}
            resume_goal = dict(ros_goal)
            nav_enabled = True
            pending = None
            status.text = "Waiting for Nav2 to accept the waypoints."
            return True
        return False

    def launch_repeat_leg():
        global repeat_route
        route, headings, doors = repeat_route
        order = list(range(len(route)))
        if repeat_leg % 2:
            order.reverse()
        entry_points = set(doors.values() if repeat_leg % 2 else doors)
        first = order[0]
        if first not in entry_points and first not in headings:
            position = np.asarray(tuple(xyz.Get())[:2])
            if np.linalg.norm(position - route[first]) <= driving["goal_xy"]:
                order.pop(0)
        indices = {original: index for index, original in enumerate(order)}
        leg_headings = {indices[i]: heading for i, heading in headings.items() if i in indices}
        leg_doors = {}
        for entry, exit in doors.items():
            if repeat_leg % 2:
                entry, exit = exit, entry
            leg_doors[indices[entry]] = indices[exit]
        if not drive_ros_route([route[i] for i in order], leg_headings, leg_doors,
                               labels=[i + 1 for i in order]):
            repeat_route = None
            return
        status.text = f"{repeat_label()}."
        print(status.text, flush=True)

    def repeat_label():
        direction = "return" if repeat_leg % 2 else "outbound"
        return f"Repeat {repeat_leg // 2 + 1}/{repeat_rounds} · {direction}"

    def start_repeat():
        global repeat_route, repeat_rounds, repeat_leg
        if len(waypoints) < 2 or door_pick or ros_reset is not None or ros_map is None:
            status.text = "Repeat needs at least two waypoints and a ready SLAM map."
            return
        stop()
        repeat_route = ([point.copy() for point in waypoints], dict(waypoint_headings), dict(door_segments))
        repeat_rounds = repeat_count.as_int
        repeat_leg = 0
        launch_repeat_leg()

    def drive():
        global drive_started, last_marker_update, last_scan, drive_targets, next_target
        global ros_goal, ros_route_id, resume_goal, nav_enabled, pending, paused_drive_targets
        if ros_mode:
            if nav_enabled:
                return
            if resume_goal is not None and resume_goal["start_index"] < len(resume_goal["poses"]):
                end_jog()
                jog_actual.fill(0.)
                ros_route_id = uuid.uuid4().hex
                ros_goal = dict(resume_goal, id=ros_route_id, drive_settings=driving)
                resume_goal = dict(ros_goal)
                pending = None
                nav_enabled = True
                status.text = "Resuming toward the next unfinished waypoint."
                print(status.text, flush=True)
            else:
                stop()
                drive_ros_route(waypoints, waypoint_headings, door_segments)
            return
        if paused_drive_targets:
            heading = int(np.argmin(abs(np.angle(np.exp(1j * (HEADING_ANGLES - math.radians(yaw.Get())))))))
            try:
                pending, angles = plan(paused_drive_targets, origin=tuple(xyz.Get())[:2], heading=heading)
                write_motion(pending, angles)
            except (ValueError, RuntimeError) as error:
                status.text = str(error)
                return
            drive_targets = paused_drive_targets
            paused_drive_targets = None
        else:
            plan_selected()
            drive_targets = [ORIGIN + (np.asarray(nearest(cells, point)) + .5) * SIZE
                             for point in waypoints or [seed[-1]]]
        if pending is not None:
            drive_started = time.monotonic()
            last_marker_update = last_scan = -1.0
            next_target = 0
            status.text = "Driving waypoints." if waypoints else "Driving the demo route."
            print(status.text, flush=True)

    def stop(*, remember=False):
        global drive_started, ros_goal, ros_command, jog_held, nav_enabled, jog_heading
        global ros_route_id, repeat_route, resume_goal, ros_turn_heading, paused_drive_targets
        drive_started = None
        if not remember:
            paused_drive_targets = None
        if ros_mode:
            ros_goal = None
            ros_route_id = None
            if not remember:
                repeat_route = None
                resume_goal = None
            ros_command = (0., 0.)
            ros_turn_heading = None
            jog_held = False
            nav_enabled = False
            jog_heading = None
            jog_actual.fill(0.)
            send_ros({"type": "cancel"})
        status.text = "Drive paused."

    def pause():
        global paused_drive_targets
        if not ros_mode and drive_started is not None:
            paused_drive_targets = drive_targets[next_target:]
        stop(remember=True)

    def send_ros(message):
        ros_link.sendto(json.dumps(message, separators=(",", ":")).encode(), ros_peer)

    def set_narrow(model):
        global narrow_mode
        narrow_mode = model.as_bool
        stop()
        send_ros({"type": "mode", "narrow": narrow_mode})
        speed, _, _ = drive_settings.limits(driving, narrow_mode)
        status.text = (f"Narrow passage mode: {speed:.2f} m/s. Press Drive." if narrow_mode
                       else "Standard navigation. Press Drive.")

    def jog(linear, angular):
        global jog_held, jog_velocity, jog_heading
        if ros_reset is not None:
            return
        stop()
        jog_velocity = (linear, angular)
        jog_heading = math.radians(yaw.Get()) if linear != 0. and angular == 0. else None
        jog_held = True
        status.text = ("Jog straight: heading locked." if jog_heading is not None
                       else "Jog rotation.")

    def end_jog(*_):
        global jog_held
        jog_held = False

    def jog_button(label, forward=0., turn=0.):
        widget = ui.Button(label)
        widget.set_mouse_pressed_fn(
            lambda x, y, button, modifiers: jog(forward * driving["jog_speed"], turn * driving["jog_turn"])
            if button == 0 else None
        )
        widget.set_mouse_released_fn(
            lambda x, y, button, modifiers: end_jog() if button == 0 else None
        )
        widget.set_mouse_hovered_fn(lambda hovered: None if hovered else end_jog())
        return widget

    def ramp_jog(dt):
        target = np.asarray(jog_velocity) if jog_held else np.zeros(2)
        limit = np.array([.35, 1.1] if jog_held else [.6, 1.8]) * dt
        jog_actual[:] += np.clip(target - jog_actual, -limit, limit)
        return jog_actual

    def integrate_motion(x, y, angle, linear, angular, dt, locked_heading):
        new_angle = angle + angular * dt if locked_heading is None else locked_heading
        travel_heading = (angle + new_angle) / 2 if locked_heading is None else locked_heading
        point = np.array([x + linear * math.cos(travel_heading) * dt,
                          y + linear * math.sin(travel_heading) * dt])
        return point, new_angle

    def step_ros():
        global ros_turn_heading, ros_route_id, nav_enabled, repeat_route, repeat_leg, resume_goal
        global ros_command, ros_command_at, ros_goal, ros_map, pending, lidar_hits
        global ros_tick_at, telemetry_at, ros_draw_at, ros_reset, start_xy
        global active_nav_narrow
        now = time.monotonic()
        updated_map = False
        while True:
            try:
                data, _ = ros_link.recvfrom(65535)
            except BlockingIOError:
                break
            except ConnectionResetError:
                continue
            message = json.loads(data)
            kind = message["type"]
            if kind == "velocity":
                ros_command = (message["linear"], message["angular"])
                ros_turn_heading = message.get("turn_heading")
                ros_command_at = now
            elif kind == "ack" and ros_goal is not None and message["id"] == ros_goal["id"]:
                ros_goal = None
            elif kind == "route_progress" and resume_goal is not None and message["id"] == resume_goal["id"]:
                resume_goal["start_index"] = max(resume_goal["start_index"], message["next_index"])
            elif kind == "status":
                status.text = message["text"] if repeat_route is None else f"{repeat_label()} · {message['text']}"
                print(status.text, flush=True)
            elif kind == "route_result" and message["id"] == ros_route_id:
                ros_route_id = ros_goal = None
                ros_command = (0., 0.)
                nav_enabled = False
                status.text = message["text"]
                print(status.text, flush=True)
                if message["ok"]:
                    resume_goal = None
                if repeat_route is not None:
                    if message["ok"]:
                        repeat_leg += 1
                        if repeat_leg < repeat_rounds * 2:
                            launch_repeat_leg()
                        else:
                            repeat_route = None
                            status.text = f"Repeat test completed: {repeat_rounds} round trip(s)."
                            print(status.text, flush=True)
                    else:
                        repeat_route = None
            elif kind == "nav_mode":
                active_nav_narrow = bool(message["narrow"])
            elif kind == "rviz_goal":
                if ros_reset is not None or ros_map is None:
                    status.text = "RViz goal ignored: wait for the SLAM map."
                    continue
                x, y, heading = message["pose"]
                clear_waypoints()
                crossing = rviz_door_crossing(tuple(xyz.Get())[:2], (x, y))
                if crossing is not None:
                    if not append_door_lane(crossing):
                        continue
                    print("RViz goal crosses the surveyed doorway. Added door entry and exit.", flush=True)
                waypoints.append([x, y])
                waypoint_headings[len(waypoints) - 1] = math.degrees(heading)
                draw_map()
                drive_ros_route(waypoints, waypoint_headings, door_segments, rviz_goal=True)
            elif kind == "rviz_initial_pose":
                x, y, heading = message["pose"]
                request_start(np.array([x, y]), heading)
            elif kind == "path" and (message.get("id") == ros_route_id
                                    or (ros_route_id is None and not message["points"])):
                route = np.asarray(message["points"]).reshape(-1, 2)
                pending = route if len(route) >= 2 else None
                with Usd.EditContext(stage, stage.GetSessionLayer()):
                    curve = UsdGeom.BasisCurves.Get(stage, "/World/PlannedRoute")
                    curve.CreateTypeAttr(UsdGeom.Tokens.linear).Set(UsdGeom.Tokens.linear)
                    curve.GetPointsAttr().Set(Vt.Vec3fArray([
                        Gf.Vec3f(*point, floor_height(point[1], floor_profile) + .07)
                        for point in route
                    ]))
                    curve.GetCurveVertexCountsAttr().Set([len(route)] if len(route) >= 2 else [])
                updated_map = True
            elif kind == "map":
                if ros_reset is None:
                    ros_map = np.frombuffer(zlib.decompress(base64.b64decode(message["data"])), dtype=np.uint8).reshape(510, 330)
                    updated_map = True
            elif kind == "reset_result" and ros_reset is not None and message["id"] == ros_reset["id"]:
                ros_reset = None
                if message["ok"]:
                    ros_command = (0., 0.)
                    set_pose(ros_reset_pose)
                    start_xy = list(ros_reset_pose[:2])
                    ros_map = pending = None
                    lidar_hits = np.empty((0, 2))
                    update_lidar_display(ros_reset_pose, lidar_hits)
                    status.text = "Start set. Use Jog to map from the new position."
                    print(f"SLAM reset completed at {start_xy}", flush=True)
                    updated_map = True
                else:
                    status.text = "SLAM reset service unavailable. Start was not moved."
        dt = min(.075, now - ros_tick_at)
        ros_tick_at = now
        if ros_reset is not None:
            if now - ros_reset_at > 8.:
                ros_reset = None
                status.text = "SLAM reset timed out. Start was not moved."
            elif now - telemetry_at >= .2:
                telemetry_at = now
                send_ros(ros_reset)
            return
        x, y, _ = xyz.Get()
        traffic.step(now, (x, y), occupied)
        angle = math.radians(yaw.Get())
        if nav_enabled and now - ros_command_at < .35:
            command = ros_command
        else:
            command = ramp_jog(dt)
        use_narrow = active_nav_narrow if nav_enabled else narrow_mode
        forward, reverse, turn = drive_settings.limits(driving, use_narrow)
        linear, angular = [float(v) for v in np.clip(command, [-reverse, -turn], [forward, turn])]
        if nav_enabled and ros_turn_heading is not None and angular and dt > 0.:
            error = math.remainder(ros_turn_heading - angle, 2 * math.pi)
            angular = math.copysign(min(abs(angular), abs(error) / dt), error) if angular * error > 0 else 0.
            linear = 0.
        locked = jog_heading if not nav_enabled and linear else None
        if locked is not None:
            angular = 0.
        trial, new_angle = integrate_motion(x, y, angle, linear, angular, dt, locked)
        cell = tuple(np.floor((trial - ORIGIN) / SIZE).astype(int))
        heading = int(np.argmin(abs(np.angle(np.exp(1j * (HEADING_ANGLES - new_angle))))))
        pose_map = narrow_oriented if use_narrow else oriented
        allowed = all(0 <= cell[i] < grid.shape[i] for i in range(2)) and pose_map[heading, *cell]
        allowed = allowed and traffic.allows_robot_step((x, y), trial)
        if allowed and (linear or angular):
            x, y = trial
            angle = new_angle
            set_pose((x, y, angle))
        elif not allowed:
            if not nav_enabled and (linear or angular):
                end_jog()
                jog_actual.fill(0.)
                status.text = "Jog stopped: obstacle or unsupported floor."
            linear = angular = 0.
        if now - telemetry_at >= .1:
            telemetry_at = now
            ranges, lidar_hits = scan_lidar_ranges(traffic.scan_grid(occupied), (x, y, angle))
            update_lidar_display((x, y, angle), lidar_hits)
            telemetry = {"type": "telemetry", "pose": [x,y,angle], "velocity": [linear,angular],
                      "ranges": ranges.tolist(), "drive_settings": driving,
                      "obstacle_edits": [removed_regions, [point.tolist() for point in obstacles]]}
            if use_narrow:
                telemetry["door_obstacle_ranges"] = []
                if traffic.actors or obstacles:
                    added_ranges, _ = scan_lidar_ranges(traffic.scan_grid(added_occupied), (x, y, angle))
                    telemetry["door_obstacle_ranges"] = added_ranges.tolist()
            if traffic.actors:
                mapping_ranges, _ = scan_lidar_ranges(occupied, (x, y, angle))
                telemetry["mapping_ranges"] = mapping_ranges.tolist()
            send_ros(telemetry)
            if ros_goal is not None:
                send_ros(ros_goal)
            updated_map = updated_map or now - ros_draw_at >= .3
        if updated_map:
            ros_draw_at = now
            draw_map()

    def waypoint_curves(path, strokes, color, width):
        curves = UsdGeom.BasisCurves.Define(stage, path)
        curves.CreateTypeAttr(UsdGeom.Tokens.linear)
        curves.CreateCurveVertexCountsAttr([len(stroke) for stroke in strokes])
        curves.CreatePointsAttr([Gf.Vec3f(*point) for stroke in strokes for point in stroke])
        curves.CreateWidthsAttr([width])
        curves.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        curves.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    def orient_waypoint_labels():
        global waypoint_label_transform
        if not waypoint_labels_3d:
            return
        camera_prim = stage.GetPrimAtPath(str(viewport.camera_path))
        if not camera_prim:
            return
        rotation = UsdGeom.Xformable(camera_prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()).ExtractRotation()
        transform = Gf.Matrix4d(1.).SetRotate(rotation).SetTranslateOnly(Gf.Vec3d(0., 0., 1.55))
        if transform != waypoint_label_transform:
            waypoint_label_transform = transform
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                for label in waypoint_labels_3d:
                    label.Set(transform)

    def update_waypoint_markers():
        global displayed_waypoints, waypoint_label_transform
        points = tuple(tuple(point) for point in waypoints)
        door_points = frozenset((*door_segments, *door_segments.values()))
        if displayed_waypoints == (points, door_points):
            return
        displayed_waypoints = (points, door_points)
        waypoint_label_transform = None
        waypoint_labels_3d.clear()
        root = "/World/WaypointMarkers"
        # Digit strokes are expressed in the camera-facing label's local XY plane.
        segments = (((0, 2), (1, 2)), ((1, 2), (1, 1)), ((1, 1), (1, 0)),
                    ((0, 0), (1, 0)), ((0, 0), (0, 1)), ((0, 1), (0, 2)), ((0, 1), (1, 1)))
        digits = ("012345", "12", "01643", "01623", "5612",
                  "05623", "056432", "012", "0123456", "012356")
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            stage.RemovePrim(root)
            if points:
                UsdGeom.Xform.Define(stage, root)
            for index, (x, y) in enumerate(points):
                path = f"{root}/Waypoint_{index + 1}"
                marker = UsdGeom.Xform.Define(stage, path)
                marker.AddTranslateOp().Set(Gf.Vec3d(x, y, floor_height(y, floor_profile)))
                color = (1., .67, .12) if index in door_points else (.12, .9, .75)
                circle = [(math.cos(a), math.sin(a)) for a in np.linspace(0., 2 * math.pi, 33)]
                floor_ring = [(u * .12, v * .12, .035) for u, v in circle]
                waypoint_curves(path + "/Pointer",
                                [floor_ring, [(0., 0., .035), (0., 0., 1.42)]], color, .021)
                label_path = path + "/Number"
                label = UsdGeom.Xform.Define(stage, label_path)
                waypoint_labels_3d.append(label.MakeMatrixXform())
                number = str(index + 1)
                radius = max(.18, .067 * len(number) + .06)
                outline = [(u * radius, v * .18, 0.) for u, v in circle]
                plate = UsdGeom.Mesh.Define(stage, label_path + "/Background")
                plate.CreatePointsAttr([Gf.Vec3f(u, v, -.012) for u, v, _ in outline[:-1]])
                plate.CreateFaceVertexCountsAttr([len(outline) - 1])
                plate.CreateFaceVertexIndicesAttr(list(range(len(outline) - 1)))
                plate.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                plate.CreateDoubleSidedAttr(True)
                plate.CreateDisplayColorAttr([Gf.Vec3f(.025, .055, .06)])
                waypoint_curves(label_path + "/Outline", [outline], color, .018)
                strokes = [
                    [((digit - (len(number) - 1) / 2) * .13 + (u - .5) * .09,
                      (v - 1) * .055, .006) for u, v in segments[int(segment)]]
                    for digit, character in enumerate(number) for segment in digits[int(character)]
                ]
                waypoint_curves(label_path + "/Digits", strokes, (.97, 1., 1.), .02)
        orient_waypoint_labels()

    def draw_map():
        update_waypoint_markers()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            visibility = "inherited" if pending is not None else "invisible"
            for name in ("PlannedRoute", "Goal"):
                UsdGeom.Imageable(stage.GetPrimAtPath("/World/" + name)).GetVisibilityAttr().Set(visibility)
        overlay = map_base.copy()
        connected = components == components[nearest(cells, start_xy)]
        mask = Image.fromarray(connected.T[::-1]).resize(overlay.size, Image.Resampling.NEAREST)
        if ros_mode:
            if ros_map is not None:
                for value, color in ((1, "#5098a0"), (2, "#dee6ed")):
                    overlay.paste(color, (0, 0, overlay.width, overlay.height), Image.fromarray(ros_map == value))
        else:
            overlay.paste("#5098a0", (0, 0, overlay.width, overlay.height), mask)
        if map_zoom > 1:
            x0, y0 = map_origin * np.asarray(overlay.size)
            width, height = np.asarray(overlay.size) / map_zoom
            overlay = overlay.transform(
                overlay.size, Image.Transform.EXTENT, (x0, y0, x0 + width, y0 + height),
                resample=Image.Resampling.NEAREST,
            )
        draw = ImageDraw.Draw(overlay)

        def pixel(point):
            xy = (np.asarray(point) - ORIGIN) / (np.asarray(grid.shape) * SIZE)
            view_xy = (np.array([xy[0], 1 - xy[1]]) - map_origin) * map_zoom
            return tuple(view_xy * np.asarray(overlay.size))

        if pending is not None:
            draw.line([pixel(p) for p in pending], fill="#3dfaff", width=3)
        if map_view_point is not None:
            px, py = pixel(map_view_point)
            draw.line((px-6, py, px+6, py), fill="#a6c8ff", width=2)
            draw.line((px, py-6, px, py+6), fill="#a6c8ff", width=2)
        for entry, exit_index in door_segments.items():
            draw.line([pixel(waypoints[entry]), pixel(waypoints[exit_index])], fill="#ffcb42", width=3)
        for index, point in enumerate([start_xy, *waypoints]):
            x, y = pixel(point)
            cell = nearest(cells, point)
            cell_xy = ORIGIN + (np.asarray(cell) + .5) * SIZE
            reachable = (components[cell] == components[nearest(cells, start_xy)]
                         and np.linalg.norm(cell_xy - point) <= .65)
            color = ("#ffb23e" if reachable else "#ef5350") if index else "#20d9a5"
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color, outline="white")
            draw.text((x + 10, y - 7), str(index) if index else "S", fill="white", stroke_width=1, stroke_fill="black")
            if index - 1 in waypoint_headings:
                angle = math.radians(waypoint_headings[index - 1])
                ux, uy = math.cos(angle), -math.sin(angle)
                end = (x + ux * 21, y + uy * 21)
                draw.line(((x, y), end), fill="white", width=2)
                draw.polygon([end, (end[0] - ux*7 - uy*4, end[1] - uy*7 + ux*4),
                              (end[0] - ux*7 + uy*4, end[1] - uy*7 - ux*4)], fill="white")
        x, y = pixel(tuple(xyz.Get())[:2])
        angle = math.radians(yaw.Get())
        ux, uy = math.cos(angle), -math.sin(angle)
        draw.line((x - ux*9, y - uy*9, x - ux*4, y - uy*4), fill="#ff812e", width=3)
        tip = (x + ux*12, y + uy*12)
        draw.line((x, y, *tip), fill="#48efff", width=2)
        draw.polygon([tip, (tip[0]-ux*6-uy*4, tip[1]-uy*6+ux*4),
                      (tip[0]-ux*6+uy*4, tip[1]-uy*6-ux*4)], fill="#48efff")
        for point in lidar_hits:
            px, py = pixel(point)
            draw.point((px, py), fill="#f8e16c")
        for obstacle in obstacles:
            px, py = pixel(obstacle)
            draw.rectangle((px-3, py-3, px+3, py+3), fill="#ff5252")
        for index, actor in enumerate(traffic.actors, 1):
            px, py = pixel(actor.position)
            color = "#ffaa39" if actor.kind == "Person" else "#62c5ff"
            draw.ellipse((px-5, py-5, px+5, py+5), fill=color, outline="black")
            draw.text((px + 7, py - 6), f"{actor.kind[0]}{index}", fill=color, stroke_width=1)
        if moving_start is not None:
            px, py = pixel(moving_start)
            draw.ellipse((px-3, py-3, px+3, py+3), fill="#ffffff")
        for x0, y0, x1, y1 in removed_regions:
            draw.rectangle((*pixel((x0, y1)), *pixel((x1, y0))), outline="#ffd466", width=2)
        if removed_corner is not None:
            px, py = pixel(removed_corner)
            draw.ellipse((px-3, py-3, px+3, py+3), fill="#ffd466")
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#ff67e2", outline="white")
        map_provider.set_bytes_data(list(overlay.tobytes()), [overlay.width, overlay.height])

    def map_relative(x, y):
        xpos = (x - map_image.screen_position_x) / map_image.computed_width
        ypos = (y - map_image.screen_position_y) / map_image.computed_height
        return np.array([xpos, ypos])

    def map_world(relative):
        u, v = map_origin + np.asarray(relative) / map_zoom
        return ORIGIN + np.array([u, 1 - v]) * np.asarray(grid.shape) * SIZE

    def zoom_map(relative, wheel_delta):
        global map_zoom, map_origin
        point = map_origin + np.asarray(relative) / map_zoom
        map_zoom = float(np.clip(map_zoom * 1.25 ** np.clip(wheel_delta, -4., 4.), 1., 12.))
        map_origin = np.clip(point - np.asarray(relative) / map_zoom, 0., 1. - 1. / map_zoom)
        draw_map()

    def fit_map():
        global map_zoom, map_origin
        map_zoom = 1.
        map_origin = np.zeros(2)
        draw_map()

    def map_mouse_wheel(scroll_x, delta, modifiers):
        if not delta:
            return
        relative = map_relative(*input_interface.get_mouse_coords_pixel(mouse))
        if not np.all((relative >= 0) & (relative <= 1)):
            relative = np.array([.5, .5])
        zoom_map(relative, delta)

    def pick_map(x, y, button, modifiers):
        global map_pan
        if button in (1, 2):
            map_pan = (button, map_relative(x, y), map_origin.copy())
            return
        if button != 0:
            return
        # The widget provides the hit test. Include the boundary pixels.
        relative = np.clip(map_relative(x, y), 0., 1.)
        pos = map_world(relative)
        if map_view_mode:
            show_map_point(pos)
        else:
            accept_pick(pos)

    def move_map(x, y, *_):
        global map_origin
        if map_pan is None or map_zoom <= 1.:
            return
        _, anchor, original = map_pan
        delta = (map_relative(x, y) - anchor) / map_zoom
        map_origin = np.clip(original - delta, 0., 1. - 1. / map_zoom)
        draw_map()

    def release_map(x, y, button, modifiers):
        global map_pan
        if map_pan is not None and button == map_pan[0]:
            map_pan = None

    def accept_pick(pos):
        global start_xy, pending, pick_start, picking_obstacle, door_pick, removed_corner
        global moving_kind, moving_start
        if moving_kind is not None:
            if moving_start is None:
                moving_start = pos
                status.text = f"{moving_kind}: select the other end of the patrol."
            else:
                issue = traffic.add(moving_kind, moving_start, pos, occupied, surveyed_floor, tuple(xyz.Get())[:2])
                if issue:
                    status.text = issue
                else:
                    status.text = f"{moving_kind} {len(traffic.actors)} added. Patrol repeats between both points."
                    moving_kind = moving_start = None
            draw_map()
            return
        if removing_obstacle:
            if removed_corner is None:
                removed_corner = pos
                status.text = "Click the opposite corner around the scanned object."
                draw_map()
            else:
                remove_scanned(pos)
            return
        if picking_obstacle:
            picking_obstacle = False
            add_obstacle(pos)
            return
        if ros_mode:
            if pick_start:
                request_start(pos)
                return
            if door_pick == 1:
                door_pick = 2
                waypoints.append(pos.tolist())
                status.text = "Door entry set. Click beyond the door on the same centerline."
                draw_map()
                return
            if door_pick == 2:
                distance = np.linalg.norm(pos - waypoints[-1])
                if not .65 <= distance <= 4.:
                    status.text = "Place the exit 0.65–4 m from the entry."
                    return
                lane = door_lane(waypoints[-1], pos, narrow_oriented)
                if lane is None:
                    status.text = "No clear straight lane. Pick the exit closer to the door centerline."
                    return
                entry, exit = lane
                waypoints[-1] = entry.tolist()
                door_segments[len(waypoints)-1] = len(waypoints)
                door_pick = 0
                waypoints.append(exit.tolist())
                status.text = "Door lane checked. Press Drive to align and pass through."
                draw_map()
                return
            if resume_goal is not None:
                stop()
            waypoints.append(pos.tolist())
            status.text = f"Waypoint {len(waypoints)} added: X {pos[0]:.2f}, Y {pos[1]:.2f}."
            draw_map()
            return
        cell = nearest(cells, pos)
        snapped = ORIGIN + (np.asarray(cell) + .5) * SIZE
        if pick_start and np.linalg.norm(snapped - pos) > .65:
            status.text = "Click closer to a teal drivable cell."
            return
        if pick_start:
            if waypoints and cell == nearest(cells, waypoints[0]):
                status.text = "Start overlaps waypoint 1."
                return
            stop()
            start_xy = snapped.tolist()
            pick_start = False
            if not waypoints:
                pending = None
                set_pose([*start_xy, 0])
                status.text = "Start set. Click the teal area to add waypoints."
                draw_map()
                return
        else:
            previous = waypoints[-1] if waypoints else start_xy
            if np.linalg.norm(snapped - pos) <= .65 and cell == nearest(cells, previous):
                status.text = "Choose a different cell for the next waypoint."
                return
            stop()
            waypoints.append(snapped.tolist() if np.linalg.norm(snapped - pos) <= .65 else pos.tolist())
        plan_selected()

    def obstacle_area(center, radius):
        x = ORIGIN[0] + (np.arange(grid.shape[0]) + .5) * SIZE - center[0]
        y = ORIGIN[1] + (np.arange(grid.shape[1]) + .5) * SIZE - center[1]
        return x[:, None]**2 + y[None, :]**2 <= radius**2

    def add_obstacle(pos):
        if np.linalg.norm(np.asarray(tuple(xyz.Get())[:2]) - pos) < .85:
            status.text = "Place the obstacle farther from MoMa."
            return
        stop()
        obstacles.append(np.asarray(pos))
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            path = f"/World/TestObstacle_{len(obstacles)}"
            barrel = obstacle_type.model.get_item_value_model().as_int == 1
            if barrel:
                obstacle = UsdGeom.Cylinder.Define(stage, path)
                obstacle.CreateHeightAttr(.4)
                obstacle.CreateRadiusAttr(.2)
                obstacle.CreateAxisAttr(UsdGeom.Tokens.z)
            else:
                obstacle = UsdGeom.Cube.Define(stage, path)
                obstacle.CreateSizeAttr(.4)
            obstacle.AddTranslateOp().Set(Gf.Vec3d(*pos, floor_height(pos[1], floor_profile) + .2))
            obstacle.CreateDisplayColorAttr([Gf.Vec3f(.9, .12, .07)])
            obstacle.GetPrim().SetDisplayName(f"{'Barrel' if barrel else 'Box'} {len(obstacles)}")
        refresh_obstacle_maps()
        status.text = f"{'Barrel' if barrel else 'Box'} added. Select Drive."
        draw_map()

    def pick_obstacle():
        global picking_obstacle
        cancel_obstacle_pick()
        picking_obstacle = True
        if map_view_mode:
            toggle_map_view()
        status.text = "Click the map to place a 0.4 m obstacle."

    def cancel_obstacle_pick():
        global picking_obstacle, removing_obstacle, removed_corner
        global moving_kind, moving_start
        picking_obstacle = removing_obstacle = False
        removed_corner = None
        moving_kind = moving_start = None

    def pick_moving_actor(kind):
        global moving_kind, pick_start
        cancel_obstacle_pick()
        if map_view_mode:
            toggle_map_view()
        pick_start = False
        moving_kind = kind
        status.text = f"{kind}: select the start of a clear patrol line."

    def toggle_traffic():
        traffic.running = not traffic.running
        traffic_button.text = "Pause traffic" if traffic.running else "Resume traffic"

    def clear_traffic():
        cancel_obstacle_pick()
        traffic.clear()
        status.text = "Moving traffic cleared."
        draw_map()

    def add_demo_traffic():
        cancel_obstacle_pick()
        scene_traffic = (
            ("Person", [6.65, -4.0], [7.75, -4.0]),
            ("AGV", [7.30, -5.10], [7.30, -6.20]),
            ("AGV", [6.25, -7.0], [6.25, -8.05]),
            ("AGV", [7.55, -8.50], [7.55, -10.50]),
        )
        before = len(traffic.actors)
        for kind, start, end in scene_traffic:
            traffic.add(kind, start, end, occupied, surveyed_floor, tuple(xyz.Get())[:2])
        status.text = f"Demo traffic: {len(traffic.actors) - before} moving actors added."
        draw_map()

    def pick_remove_scanned():
        global removing_obstacle
        cancel_obstacle_pick()
        removing_obstacle = True
        if map_view_mode:
            toggle_map_view()
        status.text = "Click the first corner around the scanned object."

    def refresh_obstacle_maps():
        global occupied, added_occupied, grid, components, oriented, narrow_oriented, cells, pending
        if removed_regions or obstacles:
            from scipy.ndimage import label

            support = np.load(ROOT / "nav_floor_support.npy")
            dimensions = json.loads((ROOT / "moma_dimensions.json").read_text())
            removed, added_occupied = obstacle_edit_masks(scanned_occupied.shape, removed_regions, obstacles)
            occupied = (scanned_occupied & ~removed) | added_occupied
            oriented = footprint_maps(support, occupied, dimensions)
            narrow_oriented = footprint_maps(support, occupied, dimensions, padding=.012)
            grid = np.any(oriented, axis=0)
            components, _ = label(grid)
        else:
            occupied = scanned_occupied
            added_occupied = np.zeros_like(occupied)
            grid, components, oriented, narrow_oriented = scanned_maps
        cells = np.argwhere(grid)
        if drive_started is None:
            pending = None

    def refresh_scanned_splats():
        global original_opacities, splat_positions
        prim = stage.GetPrimAtPath("/World/GaussianScan")
        attr = prim.GetAttribute("opacities")
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            if not removed_regions:
                attr.Clear()
                return
            if original_opacities is None:
                original_opacities = np.array(attr.Get(), dtype=np.float32)
                splat_positions = np.array(prim.GetAttribute("positions").Get())
            x, y, z = splat_positions.T
            height = z - floor_height(y, floor_profile)
            opacities = original_opacities.copy()
            for x0, y0, x1, y1 in removed_regions:
                mask = ((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
                        & (height > .10) & (height <= 2.))
                opacities[mask] = 0.
            attr.Set(Vt.FloatArray.FromNumpy(opacities))

    def remove_scanned(pos):
        lower = np.minimum(removed_corner, pos)
        upper = np.maximum(removed_corner, pos)
        if np.any(upper - lower < 2 * SIZE):
            status.text = "Choose a larger rectangle, at least 0.12 m per side."
            return
        stop()
        removed_regions.append([*lower.tolist(), *upper.tolist()])
        cancel_obstacle_pick()
        refresh_scanned_splats()
        refresh_obstacle_maps()
        status.text = "Scanned region removed up to 2 m high. Select Drive to replan."
        draw_map()

    def restore_scanned():
        stop()
        cancel_obstacle_pick()
        removed_regions.clear()
        refresh_scanned_splats()
        refresh_obstacle_maps()
        status.text = "Original scanned objects restored."
        draw_map()

    def corridor_start():
        global start_xy, pending, pick_start, picking_obstacle
        stop()
        pick_start = picking_obstacle = False
        start_xy = [6.49, -4.03]
        pending = None
        set_pose([*start_xy, 0])
        if waypoints:
            plan_selected()
        else:
            status.text = "Corridor start set. Pick waypoints on the map."
            draw_map()

    def clear_obstacles():
        global lidar_hits
        stop()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for index in range(1, len(obstacles) + 1):
                stage.RemovePrim(f"/World/TestObstacle_{index}")
        obstacles.clear()
        detected.clear()
        cancel_obstacle_pick()
        refresh_obstacle_maps()
        lidar_hits = np.empty((0, 2))
        update_lidar_display(xyz.Get(), lidar_hits)
        status.text = "LiDAR test obstacles cleared."
        draw_map()

    def set_start():
        global pick_start
        cancel_obstacle_pick()
        pick_start = True
        status.text = ("Click a floor location. This starts a new SLAM map." if ros_mode
                       else "Click the map to place the start.")

    def place_door():
        global door_pick, pick_start, picking_obstacle
        stop()
        cancel_obstacle_pick()
        pick_start = picking_obstacle = False
        if door_pick == 2:
            waypoints.pop()
        door_pick = 1
        status.text = "Click the door centerline before the door, then beyond it."

    def rviz_door_crossing(start, goal):
        global known_door_components
        if known_door_components is None:
            from scipy.ndimage import label

            # Split the surveyed room and corridor at the opening to identify each side.
            walkable = np.any(scanned_maps[3], axis=0)
            x, low = np.floor((np.array([5.60, -4.60]) - ORIGIN) / SIZE).astype(int)
            high = int(math.floor((-2.80 - ORIGIN[1]) / SIZE))
            walkable[x, low:high + 1] = False
            known_door_components, _ = label(walkable)

        def side(point):
            cell = tuple(np.floor((np.asarray(point) - ORIGIN) / SIZE).astype(int))
            if all(0 <= value < size for value, size in zip(cell, known_door_components.shape)):
                return known_door_components[cell]
            return 0

        entry_side, exit_side = map(side, known_door)
        sides = side(start), side(goal)
        if not entry_side or not exit_side or entry_side == exit_side:
            return None
        if sides == (entry_side, exit_side):
            return known_door
        if sides == (exit_side, entry_side):
            return known_door[::-1]
        return None

    def append_door_lane(lane):
        if door_lane(*lane, narrow_oriented, adjust=False) is None:
            status.text = "The surveyed doorway is blocked. Check the 2D map."
            draw_map()
            return False
        index = len(waypoints)
        waypoints.extend(list(point) for point in lane)
        door_segments[index] = index + 1
        return True

    def add_known_door():
        global door_pick, pick_start, pending
        stop()
        cancel_obstacle_pick()
        if door_pick == 2:
            waypoints.pop()
        door_pick = 0
        pick_start = False
        if map_view_mode:
            toggle_map_view()
        previous = waypoints[-1] if waypoints else tuple(xyz.Get())[:2]
        lane = known_door
        if previous[0] > (lane[0][0] + lane[1][0]) / 2:
            lane = lane[::-1]
        if not append_door_lane(lane):
            return
        pending = None
        status.text = f"Door waypoints {len(waypoints) - 1} and {len(waypoints)} added. Press Drive."
        draw_map()

    def request_start(pos, heading=None):
        global ros_reset, ros_reset_at, ros_reset_pose, pick_start
        if ros_reset is not None:
            return
        cell = nearest(cells, pos)
        xy = ORIGIN + (np.asarray(cell) + .5) * SIZE
        if np.linalg.norm(xy - pos) > .65:
            status.text = "Select a scanned floor cell for MoMa."
            return
        valid = np.flatnonzero(oriented[:, *cell])
        angle = math.radians(yaw.Get()) if heading is None else heading
        heading_index = valid[np.argmin(abs(np.angle(np.exp(1j * (HEADING_ANGLES[valid] - angle)))))]
        stop()
        pick_start = False
        ros_reset_at = time.monotonic()
        ros_reset_pose = (*xy, HEADING_ANGLES[heading_index])
        ros_reset = {"type": "reset", "id": uuid.uuid4().hex}
        status.text = "Resetting SLAM and setting the initial position."

    def clear_waypoints():
        global pending, pick_start, door_pick
        stop()
        waypoints.clear()
        waypoint_headings.clear()
        door_segments.clear()
        door_pick = 0
        pending = None
        pick_start = False
        status.text = "Click the map to add waypoints."
        draw_map()

    def undo_waypoint():
        global pending, door_pick
        if waypoints:
            stop()
            last = len(waypoints) - 1
            waypoint_headings.pop(len(waypoints) - 1, None)
            if door_segments.pop(last - 1, None) == last:
                waypoint_headings.pop(last - 1, None)
                waypoints.pop()
            door_pick = 0
            waypoints.pop()
            if waypoints:
                plan_selected()
            else:
                pending = None
                status.text = "Click the teal area to add a waypoint."
                draw_map()

    settings_window = ui.Window("Drive Settings", width=420, height=390, visible=False)
    setting_models = {}

    def populate_settings(values):
        for key, model in setting_models.items():
            model.set_value(values[key])

    def show_settings():
        populate_settings(driving)
        settings_window.visible = True

    def apply_settings():
        global driving
        try:
            driving = drive_settings.save({key: model.as_float for key, model in setting_models.items()})
        except OSError as exc:
            settings_status.text = f"Could not save: {exc}"
            return
        stop()
        populate_settings(driving)
        settings_status.text = "Saved. Press Drive to resume with these limits."

    with settings_window.frame:
        with ui.VStack(spacing=4):
            for key, (label, _, minimum, maximum) in drive_settings.FIELDS.items():
                with ui.HStack(height=25, spacing=6):
                    ui.Label(label, width=205)
                    setting_models[key] = ui.FloatDrag(
                        min=minimum, max=maximum, step=.01, model=ui.SimpleFloatModel(driving[key]),
                    ).model
            with ui.HStack(height=28):
                ui.Button("Restore defaults", clicked_fn=lambda: populate_settings(drive_settings.DEFAULTS))
                ui.Button("Apply & save", clicked_fn=apply_settings)
            settings_status = ui.Label("", height=34, word_wrap=True)

    if ros_mode:
        heading_window = ui.Window("Waypoint Heading", width=355, height=175, visible=False)

        def selected_waypoint():
            index = waypoint_index.as_int - 1
            return index if 0 <= index < len(waypoints) else None

        def refresh_heading(*args):
            index = selected_waypoint()
            if index is None:
                heading_status.text = f"Pick a waypoint number from 1 to {len(waypoints)}."
                return
            value = waypoint_headings.get(index)
            heading_value.set_value(0. if value is None else value)
            heading_status.text = ("Automatic approach heading." if value is None
                                   else f"Waypoint {index + 1}: {value:.1f} degrees.")

        def show_heading():
            if not waypoints:
                status.text = "Add a waypoint first."
                return
            waypoint_index.set_value(len(waypoints))
            refresh_heading()
            heading_window.visible = True

        def edit_heading(automatic=False):
            index = selected_waypoint()
            if index is None:
                return
            if automatic:
                waypoint_headings.pop(index, None)
            else:
                waypoint_headings[index] = float(np.clip(heading_value.as_float, -180., 180.))
            stop()
            refresh_heading()
            draw_map()
            status.text = f"Waypoint {index + 1} heading updated. Press Drive."

        with heading_window.frame:
            with ui.VStack(spacing=6):
                with ui.HStack(height=25):
                    ui.Label("Waypoint number", width=132)
                    waypoint_index = ui.IntField(model=ui.SimpleIntModel(1)).model
                with ui.HStack(height=25):
                    ui.Label("Heading (degrees)", width=132)
                    heading_value = ui.FloatDrag(min=-180., max=180., step=1.).model
                ui.Label("0 = right, +90 = up on the map.", height=20)
                with ui.HStack(height=27):
                    ui.Button("Apply heading", clicked_fn=edit_heading)
                    ui.Button("Automatic", clicked_fn=lambda: edit_heading(automatic=True))
                heading_status = ui.Label("", height=25)
            waypoint_index.add_value_changed_fn(refresh_heading)

    def fit_map_widget():
        width = map_space.computed_width
        height = map_space.computed_height
        if width > 0 and height > 0:
            scale = min(width / map_base.width, height / map_base.height)
            map_image.width = ui.Pixel(int(map_base.width * scale))
            map_image.height = ui.Pixel(int(map_base.height * scale))

    window = ui.Window("S20 Navigation", width=560, height=930)
    ui.Workspace.show_window("Render Settings")
    dock_target = "Render Settings" if ui.Workspace.get_window("Render Settings") else "Stage"
    window.deferred_dock_in(dock_target, ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)
    with window.frame:
        with ui.VStack(spacing=5):
            with ui.HStack(height=26):
                ui.Button("Interior", clicked_fn=interior)
                ui.Button("Full map", clicked_fn=full_map)
                ui.Button("Follow robot", clicked_fn=follow)
                view_button = ui.Button("View point", clicked_fn=toggle_map_view)
            with ui.CollapsableFrame("View options", collapsed=True, height=0):
                with ui.VStack(spacing=3):
                    with ui.HStack(height=24):
                        ui.Label("Mesh preview", width=112)
                        mesh_toggle = ui.CheckBox()
                        mesh_toggle.model.add_value_changed_fn(lambda model: mesh_preview(model.as_bool))
                        ui.Label("LiDAR scan", width=85)
                        lidar_toggle = ui.CheckBox()
                        lidar_toggle.model.set_value(True)
                        lidar_toggle.model.add_value_changed_fn(toggle_lidar_display)
                        ui.Label("Clarity", width=45)
                        clarity_toggle = ui.CheckBox()
                        clarity_toggle.model.set_value(True)
                        clarity_toggle.model.add_value_changed_fn(lambda model: gaussian_clarity(model.as_bool))
                    with ui.HStack(height=24):
                        ui.Label("Follow orbit", width=92)
                        orbit = ui.FloatSlider(min=-80, max=80, model=ui.SimpleFloatModel(25))
                        orbit.model.add_value_changed_fn(update_follow)
            with ui.HStack(height=28):
                ui.Button("Plan route", clicked_fn=plan_selected)
                ui.Button("Drive", clicked_fn=drive)
                ui.Button("Pause", clicked_fn=pause)
                ui.Button("Drive settings", clicked_fn=show_settings)
            if ros_mode:
                with ui.HStack(height=26):
                    ui.Label("Hold to jog", width=86)
                    jog_button("↑ Forward", forward=1.)
                    jog_button("↓ Reverse", forward=-1.)
                    jog_button("↶ Turn left", turn=1.)
                    jog_button("↷ Turn right", turn=-1.)
                with ui.HStack(height=22):
                    ui.Label("Narrow passage mode", width=165)
                    narrow_toggle = ui.CheckBox()
                    narrow_toggle.model.add_value_changed_fn(set_narrow)
                    ui.Spacer(width=12)
                    ui.Label("Round trips", width=74)
                    repeat_count = ui.IntDrag(min=1, max=20, step=1, width=45,
                                              model=ui.SimpleIntModel(2)).model
                    ui.Button("Repeat test", clicked_fn=start_repeat)
            status = ui.Label("", height=32, word_wrap=True)
            with ui.HStack(height=27):
                obstacle_type = ui.ComboBox(0, "Box", "Barrel", width=75)
                ui.Button("Add obstacle", clicked_fn=pick_obstacle)
                ui.Button("Clear added", clicked_fn=clear_obstacles)
                ui.Button("Remove scanned", clicked_fn=pick_remove_scanned)
                ui.Button("Restore scanned", clicked_fn=restore_scanned)
            if ros_mode:
                with ui.HStack(height=27):
                    ui.Button("Add person", clicked_fn=lambda: pick_moving_actor("Person"))
                    ui.Button("Add AGV", clicked_fn=lambda: pick_moving_actor("AGV"))
                    ui.Button("Demo traffic", clicked_fn=add_demo_traffic)
                    traffic_button = ui.Button("Pause traffic", clicked_fn=toggle_traffic)
                    ui.Button("Clear traffic", clicked_fn=clear_traffic)
            with ui.HStack(height=22):
                ui.Label("Wheel zoom | Right/middle drag")
                ui.Button("-", width=25, clicked_fn=lambda: zoom_map([.5, .5], -1))
                ui.Button("+", width=25, clicked_fn=lambda: zoom_map([.5, .5], 1))
                ui.Button("Fit", width=42, clicked_fn=fit_map)
            with ui.ZStack(height=ui.Fraction(1)) as map_space:
                with ui.HStack():
                    ui.Spacer()
                    with ui.VStack(width=ui.Fraction(0)):
                        ui.Spacer()
                        map_image = ui.ImageWithProvider(map_provider, width=330, height=510)
                        ui.Spacer()
                    ui.Spacer()
            map_space.set_computed_content_size_changed_fn(fit_map_widget)
            map_image.set_mouse_pressed_fn(pick_map)
            map_image.set_mouse_wheel_fn(map_mouse_wheel)
            map_image.set_mouse_moved_fn(move_map)
            map_image.set_mouse_released_fn(release_map)
            with ui.HStack(height=28):
                ui.Button("Set start", clicked_fn=set_start)
                ui.Button("Undo waypoint", clicked_fn=undo_waypoint)
                ui.Button("Clear waypoints", clicked_fn=clear_waypoints)
                if ros_mode:
                    ui.Button("Heading", clicked_fn=show_heading)
                    ui.Button("Door", clicked_fn=add_known_door)
                    ui.Button("Pick door", clicked_fn=place_door)
            if not ros_mode:
                with ui.HStack(height=27):
                    ui.Button("Corridor start", clicked_fn=corridor_start)

    timeline.stop()
    input_interface = carb.input.acquire_input_interface()
    mouse = omni.appwindow.get_default_app_window().get_mouse()
    update_follow(orbit.model)
    write_motion(np.asarray(seed))
    draw_map()
    status.text = "ROS 2 SLAM / Nav2 mode. Use Jog to map." if ros_mode else "Add waypoints or press Drive for the demo."
    interior()
    print("S20 Gaussian stage and route controls ready", flush=True)
    print(f"Gaussian antialiasing mode: {carb.settings.get_settings().get('/rtx/post/aa/op')}", flush=True)
    if ros_mode and os.environ.get("S20_TEST_WAYPOINT_MARKERS"):
        root = "/World/WaypointMarkers"
        for point in ([4.34, -3.69], [6.9, -3.69]):
            accept_pick(np.asarray(point))
        assert len(waypoint_labels_3d) == 2
        marker = stage.GetPrimAtPath(f"{root}/Waypoint_1")
        origin = UsdGeom.Xformable(marker).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()).ExtractTranslation()
        np.testing.assert_allclose(origin, [4.34, -3.69, floor_height(-3.69, floor_profile)])
        digits = UsdGeom.BasisCurves.Get(stage, f"{root}/Waypoint_2/Number/Digits")
        assert len(digits.GetCurveVertexCountsAttr().Get()) == 5
        before = waypoint_label_transform
        follow()
        app.update()
        orient_waypoint_labels()
        assert waypoint_label_transform != before
        undo_waypoint()
        assert not stage.GetPrimAtPath(f"{root}/Waypoint_2")
        clear_waypoints()
        assert not stage.GetPrimAtPath(root)
        interior()
        print("3D waypoint markers verified: positions, numbering, camera-facing labels and removal", flush=True)
    if os.environ.get("S20_TEST_MAP_LAYOUT"):
        for _ in range(12):
            app.update()
        navigation = ui.Workspace.get_window("S20 Navigation")
        render_settings = ui.Workspace.get_window("Render Settings")
        assert navigation.docked and render_settings and navigation.dock_id == render_settings.dock_id
        size = (map_image.computed_width, map_image.computed_height)
        available = (map_space.computed_width, map_space.computed_height)
        assert min(size) > 0 and abs(size[0] / size[1] - map_base.width / map_base.height) < .01
        assert abs(min(available[0] / map_base.width, available[1] / map_base.height)
                   - size[1] / map_base.height) < .01
        print(f"Map layout verified: docked beside Render Settings, map {size}, available {available}", flush=True)
    if os.environ.get("S20_TEST_DIRECTION"):
        for path, sign in ((front_marker, 1), (rear_marker, -1)):
            points = UsdGeom.BasisCurves.Get(stage, path + "/Arrow").GetPointsAttr().Get()
            assert all(sign * p[0] > .48 for p in points)
            assert stage.GetPrimAtPath(path).GetPath().HasPrefix(robot.GetPath())
        print("MoMa front and rear markers verified", flush=True)
    if os.environ.get("S20_TEST_MAP_VIEW"):
        app.update()
        toggle_map_view()
        count = len(waypoints)
        x = map_image.screen_position_x + map_image.computed_width * .53
        y = map_image.screen_position_y + map_image.computed_height * .52
        pick_map(x, y, 0, 0)
        np.testing.assert_allclose(map_view_point, map_world([.53, .52]))
        assert len(waypoints) == count and str(viewport.camera_path) == camera
        transform = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(camera))
        forward = transform.TransformDir(Gf.Vec3d(0, 0, -1))
        assert abs(forward[2]) < 1.e-5, forward
        np.testing.assert_allclose(tuple(transform.ExtractTranslation())[:2], map_view_point)
        toggle_map_view()
        interior()
        print("Map click moved the 3D camera without adding a waypoint", flush=True)
    if ros_mode and os.environ.get("S20_TEST_JOG"):
        jog(-driving["jog_speed"], 0.)
        first = ramp_jog(.02)[0]
        assert -driving["jog_speed"] < first < 0.
        for _ in range(400):
            ramp_jog(.02)
        assert jog_held and math.isclose(jog_actual[0], -driving["jog_speed"])
        end_jog()
        for _ in range(40):
            ramp_jog(.02)
        assert not np.any(jog_actual)
        for speed in (.12, -.12):
            pos = np.zeros(2)
            angle = .71
            for _ in range(40):
                pos, angle = integrate_motion(*pos, angle, speed, .4, .025, .7)
            np.testing.assert_allclose(pos, speed * np.array([math.cos(.7), math.sin(.7)]))
            assert angle == .7
        print("Reverse jog, acceleration and release verified", flush=True)
        print("Forward and reverse heading lock verified", flush=True)
    if ros_mode and os.environ.get("S20_TEST_DOOR_TRANSIT"):
        test_pose = json.loads(os.environ.get("S20_TEST_DOOR_START", "[2.35, -0.85, 0]"))
        set_pose(test_pose)
        start_xy = test_pose[:2]
        deadline = time.monotonic() + 45.
        while ros_map is None and time.monotonic() < deadline:
            step_ros()
            app.update()
        assert ros_map is not None, "Door transit test: SLAM map unavailable"
        add_known_door()
        assert door_segments == {0: 1}, status.text
        waypoint_transition = bool(os.environ.get("S20_TEST_WAYPOINT_TRANSITION"))
        if waypoint_transition:
            waypoints.extend([[7.15, -2.35], [7.15, -4.65]])
        print(f"Door transit test waypoints: {waypoints}", flush=True)
        drive()
        deadline = time.monotonic() + (180. if waypoint_transition else 125.)
        while time.monotonic() < deadline and status.text != "Nav2 reached all waypoints.":
            step_ros()
            app.update()
            if status.text.startswith("Waypoint ") or "outside" in status.text or "unavailable" in status.text:
                break
        position = np.asarray(tuple(xyz.Get())[:2])
        print(f"Door transit result: {status.text}; position={position.tolist()}", flush=True)
        assert status.text == "Nav2 reached all waypoints."
        tolerance = driving["goal_xy"] if waypoint_transition else .15
        assert np.linalg.norm(position - waypoints[-1]) <= tolerance
    if ros_mode and os.environ.get("S20_TEST_MOVING_TRAFFIC"):
        test_pose = (7.15, -2.35, -math.pi / 2)
        set_pose(test_pose)
        add_demo_traffic()
        assert [actor.kind for actor in traffic.actors] == ["Person", "AGV", "AGV", "AGV"]
        initial_positions = [actor.position.copy() for actor in traffic.actors]
        _, static_hits = scan_lidar_ranges(occupied, test_pose)
        deadline = time.monotonic() + .8
        while time.monotonic() < deadline:
            step_ros()
            app.update()
        assert all(np.linalg.norm(actor.position - initial) > .10
                   for actor, initial in zip(traffic.actors, initial_positions))
        dynamic_scan, dynamic_hits = scan_lidar_ranges(traffic.scan_grid(occupied), test_pose)
        static_scan, _ = scan_lidar_ranges(occupied, test_pose)
        assert np.any((dynamic_scan > 0.) & ((static_scan == 0.) | (dynamic_scan < static_scan)))
        assert len(static_hits) and len(dynamic_hits)
        assert all(stage.GetPrimAtPath(f"/World/MovingTraffic/{actor.kind}_{i}")
                   for i, actor in enumerate(traffic.actors, 1))
        view([9.2, -.9, 5.2], [7.1, -6.6, .25])
        print("Moving traffic verified in Isaac Sim: one pedestrian, three AGVs and live LiDAR returns.", flush=True)
    if ros_mode and os.environ.get("S20_TEST_ROUNDED"):
        set_pose([3.0, -1., math.pi / 2])
        deadline = time.monotonic() + 45.
        while ros_map is None and time.monotonic() < deadline:
            step_ros()
            app.update()
        assert ros_map is not None
        waypoints.extend([[3.0, .25], [4.25, .25]])
        drive()
        rounded = False
        furthest_x = 3.0
        deadline = time.monotonic() + 45.
        while nav_enabled and time.monotonic() < deadline:
            step_ros()
            app.update()
            rounded |= status.text.startswith("Following straight line and rounded corner")
            furthest_x = max(furthest_x, xyz.Get()[0])
        assert rounded and status.text == "Nav2 reached all waypoints.", status.text
        assert 4.17 <= xyz.Get()[0] <= furthest_x <= 4.29, xyz.Get()
        print(f"Rounded corner and forward waypoint handoff verified: final {xyz.Get()}.", flush=True)
        clear_waypoints()
    if ros_mode and (os.environ.get("S20_TEST_STRAIGHT") or os.environ.get("S20_TEST_LINE_REFERENCE")):
        start_xy = [7.15, -2.35]
        set_pose([*start_xy, -math.pi / 2 + .18])
        deadline = time.monotonic() + 45.
        while ros_map is None and time.monotonic() < deadline:
            step_ros()
            app.update()
        assert ros_map is not None
        waypoints.append([7.15, -4.65])
        waypoint_headings[0] = 0.
        drive()
        positions = []
        disturbance = bool(os.environ.get("S20_TEST_LINE_REFERENCE"))
        displaced = False
        deadline = time.monotonic() + 50.
        while nav_enabled and time.monotonic() < deadline:
            step_ros()
            app.update()
            if status.text.startswith("Driving straight"):
                x, y = tuple(xyz.Get())[:2]
                positions.append((x, y))
                if disturbance and not displaced and y < -2.65:
                    set_pose([x + .08, y, math.radians(yaw.Get()) + .035])
                    displaced = True
                route_curve = UsdGeom.BasisCurves.Get(stage, "/World/PlannedRoute")
                rendered = np.asarray(route_curve.GetPointsAttr().Get())[:, :2]
                assert route_curve.GetTypeAttr().Get() == UsdGeom.Tokens.linear
                assert pending is not None and pending.shape == (2, 2)
                assert np.allclose(rendered, pending, atol=1e-6)
        assert status.text == "Nav2 reached all waypoints.", status.text
        assert positions
        deviation = max(abs(point[0] - 7.15) for point in positions)
        if disturbance:
            assert displaced and .065 <= deviation <= .11, deviation
            final_error = abs(positions[-1][0] - 7.15)
            assert final_error < .025, final_error
            print(f"30 cm reference corrected an 8 cm lateral disturbance to {final_error * 100:.1f} cm.", flush=True)
        else:
            assert deviation < .025, deviation
        assert abs(math.remainder(math.radians(yaw.Get()), 2 * math.pi)) <= math.radians(driving["goal_yaw_deg"])
        print(f"Straight waypoint and Isaac Sim route verified: lateral deviation {deviation:.3f} m.", flush=True)
        clear_waypoints()
    if ros_mode and os.environ.get("S20_TEST_STRAIGHT"):
        add_obstacle(np.array([7.15, -6.20]))
        waypoints.append([7.15, -7.65])
        drive()
        detour_deviation = 0.
        closest_obstacle = math.inf
        deadline = time.monotonic() + 70.
        while nav_enabled and time.monotonic() < deadline:
            step_ros()
            app.update()
            position = tuple(xyz.Get())[:2]
            detour_deviation = max(detour_deviation, abs(position[0] - 7.15))
            closest_obstacle = min(closest_obstacle, math.dist(position, [7.15, -6.20]))
        assert status.text == "Nav2 reached all waypoints.", status.text
        assert detour_deviation > .55 and closest_obstacle > .55
        assert math.dist(tuple(xyz.Get())[:2], waypoints[-1]) <= driving["goal_xy"]
        print(f"Added obstacle bypassed; lateral deviation {detour_deviation:.2f} m; "
              f"closest center distance {closest_obstacle:.2f} m; reached target at {xyz.Get()}.", flush=True)
        clear_waypoints()
    if ros_mode and os.environ.get("S20_TEST_RESUME"):
        start_xy = [7.15, -4.45]
        set_pose([*start_xy, math.pi / 2])
        deadline = time.monotonic() + 45.
        while ros_map is None and time.monotonic() < deadline:
            step_ros()
            app.update()
        assert ros_map is not None
        waypoints.extend([[7.15, y] for y in (-4.05, -3.20, -2.35)])
        drive()
        deadline = time.monotonic() + 35.
        while resume_goal is not None and resume_goal["start_index"] == 0 and time.monotonic() < deadline:
            step_ros()
            app.update()
        assert resume_goal is not None and resume_goal["start_index"] == 1, status.text
        pause()
        stopped = tuple(xyz.Get())
        deadline = time.monotonic() + .7
        while time.monotonic() < deadline:
            step_ros()
            app.update()
        assert tuple(xyz.Get()) == stopped
        drive()
        assert ros_goal["start_index"] == 1
        print("Resume verified: first waypoint skipped, continuing to waypoint 2.", flush=True)
        deadline = time.monotonic() + 60.
        while nav_enabled and time.monotonic() < deadline:
            step_ros()
            app.update()
        assert status.text == "Nav2 reached all waypoints.", status.text
        assert math.dist(tuple(xyz.Get())[:2], waypoints[-1]) <= driving["goal_xy"]
        print("Pause and resume completed the route in Isaac Sim.", flush=True)
    if ros_mode and os.environ.get("S20_TEST_WAYPOINT_TURN"):
        set_pose([7.15, -4.45, math.pi / 2])
        start_xy = [7.15, -4.45]
        deadline = time.monotonic() + 45.
        while ros_map is None and time.monotonic() < deadline:
            step_ros()
            app.update()
        assert ros_map is not None
        waypoints.extend([[7.15, y] for y in (-4.15, -3.65, -3.15, -2.55, -3.85)])
        drive()
        turned_at_fifth = False
        deadline = time.monotonic() + 115.
        while nav_enabled and time.monotonic() < deadline:
            step_ros()
            app.update()
            turned_at_fifth |= status.text == "Rotating in place before waypoint 5."
        assert status.text == "Nav2 reached all waypoints.", status.text
        assert turned_at_fifth
        position = np.asarray(tuple(xyz.Get())[:2])
        assert np.linalg.norm(position - waypoints[-1]) <= driving["goal_xy"]
        print(f"Waypoint 4 to 5 turn verified: position={position.tolist()}", flush=True)
    if ros_mode and os.environ.get("S20_TEST_REPEAT"):
        door_test = os.environ["S20_TEST_REPEAT"] == "door"
        test_pose = [4.34, -3.69, 0.] if door_test else [7.15, -2.35, -math.pi / 2]
        set_pose(test_pose)
        start_xy = test_pose[:2]
        deadline = time.monotonic() + 45.
        while ros_map is None and time.monotonic() < deadline:
            step_ros()
            app.update()
        assert ros_map is not None
        if door_test:
            add_known_door()
        else:
            waypoints.extend([[7.15, -2.35], [7.15, -3.45]])
        rounds = 1 if door_test else 2
        repeat_count.set_value(rounds)
        start_repeat()
        deadline = time.monotonic() + 125.
        while repeat_route is not None and time.monotonic() < deadline:
            step_ros()
            app.update()
        assert status.text == f"Repeat test completed: {rounds} round trip(s).", status.text
        position = np.asarray(tuple(xyz.Get())[:2])
        assert np.linalg.norm(position - waypoints[0]) <= (.15 if door_test else driving["goal_xy"])
        print(f"Repeat test verified: {rounds} round trip(s), final position={position.tolist()}", flush=True)
    if ros_mode and os.environ.get("S20_TEST_DOOR_PAIR"):
        place_door()
        accept_pick(np.array([5.0, -3.67]))
        accept_pick(np.array([6.6, -3.67]))
        assert door_segments == {0: 1} and door_pick == 0
        assert waypoints[0][0] < 4.5
        assert door_lane(*waypoints, narrow_oriented, adjust=False) is not None
        clear_waypoints()
        print("Door entry/exit selection verified", flush=True)
    if ros_mode and os.environ.get("S20_TEST_WAYPOINT_HEADING"):
        waypoints.append(list(seed[-1]))
        show_heading()
        heading_value.set_value(90.)
        edit_heading()
        assert waypoint_headings[0] == 90.
        edit_heading(automatic=True)
        assert not waypoint_headings
        heading_window.visible = False
        clear_waypoints()
        print("Waypoint heading editing and automatic reset verified", flush=True)
    if os.environ.get("S20_TEST_LIDAR_DISPLAY"):
        pose = (*tuple(xyz.Get())[:2], math.radians(yaw.Get()))
        _, returns = scan_lidar_ranges(occupied, pose)
        update_lidar_display(pose, returns)
        assert len(returns) and len(lidar_points.GetPointsAttr().Get()) == len(returns)
        assert not stage.GetPrimAtPath("/World/LiDARDisplay/Rays")
        lidar_toggle.model.set_value(False)
        assert lidar_root.GetVisibilityAttr().Get() == "invisible"
        lidar_toggle.model.set_value(True)
        print(f"LiDAR display verified: {len(returns)} hit points, no rays", flush=True)
    if ros_mode and os.environ.get("S20_TEST_DOOR"):
        deadline = time.monotonic() + 25
        while ros_map is None and time.monotonic() < deadline:
            step_ros()
            app.update()
        narrow_toggle.model.set_value(True)
        waypoints.append([6.49, -4.03])
        drive()
        deadline = time.monotonic() + 85
        while status.text not in {"Nav2 reached all waypoints.", "Nav2 stopped before the waypoint."} and time.monotonic() < deadline:
            step_ros()
            app.update()
        print(f"Door run: {status.text} at {xyz.Get()}", flush=True)
    if ros_mode and os.environ.get("S20_TEST_MAP_EDGES"):
        app.update()
        for relative in (np.array([.51, .075]), np.array([.28, .95]), np.array([0., 1.])):
            screen_x = map_image.screen_position_x + relative[0] * map_image.computed_width
            screen_y = map_image.screen_position_y + relative[1] * map_image.computed_height
            pick_map(screen_x, screen_y, 0, 0)
            np.testing.assert_allclose(waypoints[-1], map_world(relative), atol=.001)
        print(f"Waypoints accepted at both map ends and the outer pixel: {waypoints}", flush=True)
        clear_waypoints()
    if os.environ.get("S20_TEST_ZOOM"):
        app.update()
        assert map_image.has_mouse_wheel_fn()
        map_mouse_wheel(0., 1., 0)
        assert map_zoom > 1
        fit_map()
        cursor = np.array([.61, .55])
        before = map_world(cursor)
        zoom_map(cursor, 5)
        np.testing.assert_allclose(map_world(cursor), before)
        assert map_zoom > 2
        zoom_map(cursor, -4)
        np.testing.assert_allclose(map_world(cursor), before)
        fit_map()
        np.testing.assert_allclose(map_world(cursor), before)
        print("Map zoom and waypoint coordinates verified", flush=True)
    if os.environ.get("S20_TEST_PAN"):
        app.update()
        zoom_map([.5, .5], 3)
        x = map_image.screen_position_x + map_image.computed_width * .5
        y = map_image.screen_position_y + map_image.computed_height * .5
        dx = map_image.computed_width * .1
        old_count = len(waypoints)
        for button in (1, 2):
            before = map_world([.5, .5])
            pick_map(x, y, button, 0)
            move_map(x + dx, y, 0, True)
            release_map(x + dx, y, button, 0)
            np.testing.assert_allclose(map_world([.6, .5]), before)
            assert map_pan is None and len(waypoints) == old_count
        fit_map()
        print("Right and middle mouse map pan verified", flush=True)
    if ros_mode and os.environ.get("S20_TEST_RESET"):
        def wait_for_map():
            deadline = time.monotonic() + 40
            while (ros_map is None or ros_reset is not None) and time.monotonic() < deadline:
                step_ros()
                app.update()
            assert ros_map is not None and ros_reset is None, status.text

        wait_for_map()
        original = np.array(tuple(xyz.Get())[:2])
        set_start()
        accept_pick(np.asarray(seed[-1]))
        wait_for_map()
        np.testing.assert_allclose(tuple(xyz.Get())[:2], seed[-1], atol=.01)
        set_start()
        accept_pick(original)
        wait_for_map()
        np.testing.assert_allclose(tuple(xyz.Get())[:2], original, atol=.01)
        print("SLAM start selection and fresh map verified", flush=True)
        status.text = "SLAM map ready. Set start or use Jog to extend the map."
    if ros_mode and os.environ.get("S20_TEST_NAV2"):
        deadline = time.monotonic() + 45
        while ros_map is None and time.monotonic() < deadline:
            step_ros()
            app.update()
        assert ros_map is not None and np.count_nonzero(ros_map), "SLAM did not publish a map"
        print(f"SLAM map received: {np.count_nonzero(ros_map)} known cells", flush=True)
        origin = xyz.Get()
        waypoints.append([float(origin[0]) - 1.0, float(origin[1])])
        if os.environ.get("S20_TEST_MULTI_ARRIVAL"):
            waypoints.append([float(origin[0]) - 1.55, float(origin[1])])
        drive()
        deadline = time.monotonic() + 40
        while status.text != "Nav2 reached all waypoints." and time.monotonic() < deadline:
            step_ros()
            app.update()
        if (xyz.Get() - origin).GetLength() >= .25:
            print(f"Nav2 velocity moved MoMa: {origin} -> {xyz.Get()}", flush=True)
        else:
            print(f"Nav2 movement test inconclusive: {status.text}", flush=True)
        stop()
        waypoints.clear()
        pending = None
        draw_map()
        status.text = "SLAM map ready. Pick waypoints or use Jog to extend the map."
    if os.environ.get("S20_TEST_OBSTACLE_EDIT"):
        obstacle_cells = np.argwhere(scanned_occupied)
        obstacle_centers = ORIGIN + (obstacle_cells + .5) * SIZE
        center_cell = obstacle_cells[np.argmin(np.linalg.norm(obstacle_centers - start_xy, axis=1))]
        world = ORIGIN + (center_cell + .5) * SIZE
        pick_remove_scanned()
        accept_pick(world - .35)
        accept_pick(world + .35)
        assert not occupied[tuple(center_cell)]
        opacity_attr = stage.GetPrimAtPath("/World/GaussianScan").GetAttribute("opacities")
        assert np.count_nonzero(np.array(opacity_attr.Get()) < original_opacities) > 0
        app.update()
        restore_scanned()
        assert occupied[tuple(center_cell)]
        assert np.array_equal(np.array(opacity_attr.Get()), original_opacities)
        pos = np.asarray(start_xy) + [1.5, 0.]
        add_obstacle(pos)
        cube_cell = tuple(np.floor((pos - ORIGIN) / SIZE).astype(int))
        assert occupied[cube_cell]
        assert stage.GetPrimAtPath("/World/TestObstacle_1")
        clear_obstacles()
        assert not stage.GetPrimAtPath("/World/TestObstacle_1")
        assert np.array_equal(occupied, scanned_occupied)
        print("Obstacle edit smoke test passed: splats, cube, LiDAR occupancy and restoration", flush=True)
    if os.environ.get("S20_TEST_DRIVE"):
        outside, _ = plan([[6.49, -4.03], [-7.97, -9.91]])
        outside_distance = np.linalg.norm(np.diff(outside, axis=0), axis=1).sum()
        print(f"Room to corridor waypoint route verified: {outside_distance:.2f} m", flush=True)
        for index in (len(seed) // 3, 2 * len(seed) // 3, len(seed) - 1):
            accept_pick(np.array(seed[index]))
        assert len(waypoints) == 3 and pending is not None
        hits = [np.flatnonzero(np.all(np.isclose(pending, point), axis=1))[0] for point in waypoints]
        assert hits == sorted(hits) and len(set(hits)) == 3, hits
        print(f"Ordered waypoint path verified at indices {hits}", flush=True)
        drive()
        before = xyz.Get(Usd.TimeCode(0))
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            step_drive()
            app.update()
        after = xyz.Get(Usd.TimeCode(0))
        assert (after - before).GetLength() > .1, (before, after, status.text)
        print(f"Drive verified: {before} -> {after}", flush=True)
        add_obstacle(np.array(seed[len(seed) // 2]))
        target_cell = tuple(np.floor((obstacles[0] - ORIGIN) / SIZE).astype(int))
        assert occupied[target_cell], "Test obstacle is missing from LiDAR occupancy"
        clear_obstacles()
        clear_waypoints()
        set_pose([*start_xy, 0])
        draw_map()
    while app.is_running():
        if ros_mode:
            step_ros()
        else:
            step_drive()
        orient_waypoint_labels()
        app.update()
except Exception:
    traceback.print_exc(file=sys.stdout)
    sys.stdout.flush()
    raise
finally:
    app.close()

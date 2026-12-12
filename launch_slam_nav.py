"""Start the project-local SLAM Toolbox and Navigation2 stack."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import yaml
from drive_settings import CORRIDOR_INFLATION, MAX_FORWARD_SPEED
from robot_profile import footprint as simulator_footprint, robot_name
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription, LaunchService
from launch.actions import ExecuteProcess, IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

ROOT = Path(__file__).parent
NAV = Path(get_package_share_directory("nav2_bringup"))
SLAM = Path(get_package_share_directory("slam_toolbox"))

def materialize(hardware=None):
    m20_simulation = hardware is None and robot_name() == "m20"
    config = yaml.safe_load((NAV / "params/nav2_params.yaml").read_text(encoding="utf8"))
    footprint = simulator_footprint()
    for costmap in ("local_costmap", "global_costmap"):
        params = config[costmap][costmap]["ros__parameters"]
        params.pop("robot_radius", None)
        params["footprint"] = footprint
        params["track_unknown_space"] = costmap == "global_costmap"
        if costmap == "local_costmap":
            params["width"] = params["height"] = 6
            if hardware is None:
                params["resolution"] = .025
        if hardware is None and costmap == "global_costmap":
            params["inflation_layer"].update({
                key.rsplit(".", 1)[-1]: value for key, value in CORRIDOR_INFLATION.items()
            })
        if "static_layer" not in params["plugins"]:
            params["plugins"].insert(0, "static_layer")
        params["static_layer"].update({
            "plugin": "nav2_costmap_2d::StaticLayer",
            "map_topic": "/s20/nav_map",
            "map_subscribe_transient_local": True,
            "subscribe_to_updates": False,
        })
        for layer in ("obstacle_layer", "voxel_layer"):
            scan = params.get(layer, {}).get("scan", {})
            if scan.get("clearing"):
                scan["inf_is_valid"] = True
    planner = config["planner_server"]["ros__parameters"]
    for name in planner["planner_plugins"]:
        planner[name]["allow_unknown"] = False
    planner["planner_plugins"].append("Narrow")
    planner["Narrow"] = {
        "plugin": "nav2_smac_planner::SmacPlannerHybrid",
        "motion_model_for_search": "REEDS_SHEPP",
        "angle_quantization_bins": 32,
        "minimum_turning_radius": .23,
        "lookup_table_size": 3.,
        "allow_unknown": False,
        "tolerance": .15,
        "max_planning_time": 4.,
        "max_iterations": 700000,
        "reverse_penalty": 1.7,
        "change_penalty": .12,
        "cost_penalty": 1.3,
        "smooth_path": False,
    }
    planner["planner_plugins"].append("DoorApproach")
    planner["DoorApproach"] = dict(planner["Narrow"], tolerance=.025)
    planner["planner_plugins"].append("ForwardNarrow")
    planner["ForwardNarrow"] = dict(planner["Narrow"], motion_model_for_search="DUBIN")
    if hardware is None:
        planner["planner_plugins"].append("RvizClearance")
        planner["RvizClearance"] = dict(planner["ForwardNarrow"], minimum_turning_radius=.55,
                                        cost_penalty=4.5, max_planning_time=5.)
    controller = config["controller_server"]["ros__parameters"]
    controller["enable_stamped_cmd_vel"] = False
    controller["controller_plugins"].append("NarrowTrack")
    controller["NarrowTrack"] = {
        "plugin": "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
        "desired_linear_vel": .12,
        "lookahead_dist": .14,
        "min_lookahead_dist": .10,
        "max_lookahead_dist": .4,
        "use_velocity_scaled_lookahead_dist": False,
        "use_rotate_to_heading": False,
        "allow_reversing": True,
        "use_collision_detection": True,
        "max_allowed_time_to_collision_up_to_carrot": .8,
        "use_cost_regulated_linear_velocity_scaling": False,
        "regulated_linear_scaling_min_speed": .055,
        "min_approach_linear_velocity": .035,
        "transform_tolerance": .2,
    }
    controller["controller_plugins"].append("DoorAlign")
    controller["DoorAlign"] = dict(controller["NarrowTrack"], lookahead_dist=.09,
                                   min_lookahead_dist=.07, desired_linear_vel=.08)
    controller["controller_plugins"].append("ForwardNarrow")
    controller["ForwardNarrow"] = dict(controller["NarrowTrack"], allow_reversing=False)
    if hardware is None:
        controller["controller_plugins"].append("RoundedWaypoint")
        controller["RoundedWaypoint"] = dict(
            controller["ForwardNarrow"], desired_linear_vel=.50, lookahead_dist=.32,
            use_rotate_to_heading=True, rotate_to_heading_angular_vel=.35,
            max_angular_accel=.85, min_approach_linear_velocity=.08,
        )
        if m20_simulation:
            controller["controller_plugins"].append("ContinuousCorner")
            controller["ContinuousCorner"] = dict(
                controller["RoundedWaypoint"], use_rotate_to_heading=False,
                desired_linear_vel=MAX_FORWARD_SPEED, lookahead_dist=.40,
                use_regulated_linear_velocity_scaling=True,
                regulated_linear_scaling_min_radius=1.2,
                regulated_linear_scaling_min_speed=.12,
            )
            controller["controller_plugins"].append("M20RvizTrack")
            controller["M20RvizTrack"] = dict(
                controller["RoundedWaypoint"], desired_linear_vel=.55, lookahead_dist=.55,
                use_regulated_linear_velocity_scaling=True,
                regulated_linear_scaling_min_radius=.9,
                regulated_linear_scaling_min_speed=.12,
                max_angular_accel=.75, rotate_to_heading_angular_vel=.28,
                rotate_to_heading_min_angle=.70,
            )
    controller["goal_checker_plugins"].append("door_goal_checker")
    controller["door_goal_checker"] = {
        "plugin": "nav2_controller::SimpleGoalChecker",
        "stateful": False,
        "xy_goal_tolerance": .035,
        "yaw_goal_tolerance": 3.141592653589793,
    }
    controller["goal_checker_plugins"].insert(0, "position_goal_checker")
    controller["position_goal_checker"] = {
        "plugin": "nav2_controller::PositionGoalChecker",
        "xy_goal_tolerance": .25,
    }
    controller["progress_checker"].update({
        "plugin": "nav2_controller::PoseProgressChecker",
        "required_movement_radius": .12,
        "required_movement_angle": .12,
        "movement_time_allowance": 24.,
    })
    controller["progress_checker_plugins"].append("waypoint_progress")
    controller["waypoint_progress"] = dict(controller["progress_checker"], movement_time_allowance=10.)
    follow = controller["FollowPath"]
    for key, value in dict(vx_max=MAX_FORWARD_SPEED, vx_min=0., wz_max=.75, ax_max=.85, ax_min=-.85).items():
        if key in follow:
            follow[key] = value
    follow.update({"wz_std": .18, "az_max": 1.2})
    follow.update({
        "primary_controller": follow["plugin"],
        "plugin": "nav2_rotation_shim_controller::RotationShimController",
        "angular_dist_threshold": .70,
        "angular_disengage_threshold": .20,
        "forward_sampling_distance": .35,
        "rotate_to_heading_angular_vel": .48,
        "max_angular_accel": .9,
        "rotate_to_heading_once": True,
    })
    follow["PathAlignCritic"]["cost_weight"] = 17.
    follow["PathAngleCritic"]["cost_weight"] = 3.5
    follow["GoalCritic"]["threshold_to_consider"] = .75
    follow["PathFollowCritic"]["threshold_to_consider"] = .75
    if hardware is None:
        follow.update({"wz_std": .14, "az_max": .95, "vx_std": .25})
        follow["PathFollowCritic"].update({"cost_weight": 9., "offset_from_furthest": 9})
        follow["CostCritic"].update({"consider_footprint": True, "cost_weight": 3.2})
        planner["GridBased"]["use_astar"] = True
    collision = config["collision_monitor"]["ros__parameters"]
    collision["base_frame_id"] = "base_link"
    collision["enable_stamped_cmd_vel"] = False
    if m20_simulation:
        # The simulated LaserScan is an instantaneous sample in a static laser frame.
        collision["base_shift_correction"] = False
    for name in ("behavior_server", "velocity_smoother"):
        config[name]["ros__parameters"]["enable_stamped_cmd_vel"] = False
    config["behavior_server"]["ros__parameters"].update(
        {"min_rotational_vel": .10, "max_rotational_vel": .45, "simulate_ahead_time": .65}
    )
    velocity = config["velocity_smoother"]["ros__parameters"]
    velocity["max_velocity"] = [MAX_FORWARD_SPEED, 0., 1.]
    velocity["min_velocity"] = [-.15, 0., -1.]
    velocity["deadband_velocity"][2] = .025
    velocity["max_accel"][0] = .85
    velocity["max_decel"][0] = -.85
    velocity["max_accel"][2] = 1.2 if hardware is None else 1.8
    velocity["max_decel"][2] = -velocity["max_accel"][2]
    mapper = yaml.safe_load((SLAM / "config/mapper_params_online_async.yaml").read_text(encoding="utf8"))
    mapper["slam_toolbox"]["ros__parameters"].update({
        "base_frame": "base_link",
        "scan_topic": "/s20/slam_scan",
        "resolution": .05,
        "map_update_interval": 1.0,
        "minimum_time_interval": .15,
        "minimum_travel_distance": .12,
        "minimum_travel_heading": .1,
        "max_laser_range": 7.0,
        "use_sim_time": False,
    })
    build = ROOT / ".ros-config"
    if m20_simulation:
        build /= "m20"
    if hardware is not None:
        from moma_hardware import INPUT_COMMAND

        build /= "hardware"
        base, odom = hardware["base_frame"], hardware["odom_frame"]
        for costmap in ("local_costmap", "global_costmap"):
            params = config[costmap][costmap]["ros__parameters"]
            params["robot_base_frame"] = base
            params["static_layer"]["map_topic"] = "/map"
        config["local_costmap"]["local_costmap"]["ros__parameters"]["global_frame"] = odom
        for node in ("bt_navigator", "behavior_server", "docking_server"):
            params = config[node]["ros__parameters"]
            params["robot_base_frame"] = base
            if "local_frame" in params:
                params["local_frame"] = odom
        collision["base_frame_id"] = base
        collision["odom_frame_id"] = odom
        collision["cmd_vel_out_topic"] = INPUT_COMMAND
        mapper["slam_toolbox"]["ros__parameters"].update({
            "base_frame": base, "odom_frame": odom, "scan_topic": "/scan",
        })
        footprint = [[hardware["length_m"] * x / 2, hardware["width_m"] * y / 2]
                     for x, y in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        for costmap in ("local_costmap", "global_costmap"):
            config[costmap][costmap]["ros__parameters"]["footprint"] = str(footprint)
        follow["vx_max"] = hardware["max_linear_mps"]
        follow["wz_max"] = hardware["max_angular_radps"]
        follow["rotate_to_heading_angular_vel"] = hardware["max_angular_radps"]
        velocity["max_velocity"] = [hardware["max_linear_mps"], 0., hardware["max_angular_radps"]]
        velocity["min_velocity"] = [0., 0., -hardware["max_angular_radps"]]
    build.mkdir(parents=True, exist_ok=True)
    nav_path, slam_path = build / "nav.yaml", build / "slam.yaml"
    bt_dir = Path(get_package_share_directory("nav2_bt_navigator")) / "behavior_trees"
    bt = ET.parse(bt_dir / "navigate_to_pose_w_replanning_and_recovery.xml")
    behavior = bt.find("./BehaviorTree")
    recovery = behavior.find("./RecoveryNode")
    pipeline = recovery.find("./PipelineSequence")
    if hardware is None:
        rate = pipeline.find("./RateController")
        rate.set("hz", "0.5")
        planning = rate.find("./RecoveryNode")
        plan = planning.find("./ComputePathToPose")
        plan.set("path", "{raw_path}")
        planning.remove(plan)
        sequence = ET.Element("Sequence", name="PlanAndSmooth")
        planning.insert(0, sequence)
        sequence.append(plan)
        smooth_or_raw = ET.SubElement(sequence, "Fallback")
        ET.SubElement(smooth_or_raw, "SmoothPath", unsmoothed_path="{raw_path}",
                      smoothed_path="{path}", smoother_id="simple_smoother",
                      max_smoothing_duration="0.2", server_timeout="200",
                      check_for_collisions="true", error_code_id="{smoothing_error_code}")
        ET.SubElement(smooth_or_raw, "SetBlackboard", output_key="path", value="{raw_path}")
    follow_recovery = pipeline.find("./RecoveryNode[@name='FollowPath']")
    follow_path = follow_recovery.find("./FollowPath")
    pipeline.remove(follow_recovery)
    pipeline.append(follow_path)
    behavior.remove(recovery)
    behavior.append(pipeline)
    follow_path.set("progress_checker_id", "waypoint_progress")
    follow_path.set("goal_checker_id", "general_goal_checker")
    bt.write(build / "navigate_with_heading.xml", encoding="utf-8")
    position_tree = build / "navigate_to_position.xml"
    follow_path.set("goal_checker_id", "position_goal_checker")
    if m20_simulation:
        follow_path.set("controller_id", "M20RvizTrack")
    bt.write(position_tree, encoding="utf-8")
    config["bt_navigator"]["ros__parameters"]["default_nav_to_pose_bt_xml"] = position_tree.as_posix()
    nav_path.write_text(yaml.safe_dump(config), encoding="utf8")
    slam_path.write_text(yaml.safe_dump(mapper), encoding="utf8")
    return nav_path, slam_path

def main():
    nav_path, slam_path = materialize()
    launch = LaunchService()
    nodes = [
        ExecuteProcess(cmd=[sys.executable, str(ROOT / "ros_navigation.py")], output="screen"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(SLAM / "launch/online_async_launch.py")),
            launch_arguments={"slam_params_file": str(slam_path), "use_sim_time": "false",
                              "autostart": "true"}.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(NAV / "launch/navigation_launch.py")),
            launch_arguments={"params_file": str(nav_path), "use_sim_time": "false",
                              "autostart": "false", "use_composition": "False"}.items(),
        ),
    ]
    launch.include_launch_description(LaunchDescription([
        SetEnvironmentVariable("ROS_DOMAIN_ID", "37"),
        SetEnvironmentVariable("RMW_IMPLEMENTATION", "rmw_zenoh_cpp"),
        SetEnvironmentVariable("ZENOH_CONFIG_OVERRIDE", "connect/endpoints=[\"tcp/127.0.0.1:17447\"]"),
        Node(package="rmw_zenoh_cpp", executable="rmw_zenohd", output="screen",
             additional_env={"ZENOH_CONFIG_OVERRIDE": "listen/endpoints=[\"tcp/127.0.0.1:17447\"]"}),
        TimerAction(period=2., actions=nodes),
    ]))
    return launch.run()

if __name__ == "__main__":
    raise SystemExit(main())

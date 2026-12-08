"""Connect native ROS 2 MoMa sensors to the S20 project."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from nav2_msgs.srv import ManageLifecycleNodes
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener
from robot_description import publish_description

ROOT = Path(__file__).resolve().parent
INPUT_COMMAND = "/s20/hardware/filtered_cmd_vel"
SENSOR_TIMEOUT = .6
COMMAND_TIMEOUT = .3


def load_config(path, enable_motion):
    defaults = json.loads((ROOT / "moma-hardware.example.json").read_text())
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or config.keys() - defaults.keys():
        raise ValueError("Use the keys in moma-hardware.example.json.")
    config = defaults | config
    urdf = config["urdf_file"]
    if not isinstance(urdf, str):
        raise ValueError("Set urdf_file to a URDF path or an empty string.")
    if urdf:
        local = path.parent / urdf
        config["urdf_file"] = str((local if local.is_file() else ROOT / urdf).resolve(strict=True))
    domain = config["ros_domain_id"]
    if type(domain) is not int or not 0 <= domain <= 101 or domain == 37:
        raise ValueError("Select the robot's ROS domain, outside the simulator's domain 37.")
    if config["rmw_implementation"] not in {"rmw_fastrtps_cpp", "rmw_cyclonedds_cpp", "rmw_zenoh_cpp"}:
        raise ValueError("Select a supported ROS middleware matching the robot.")
    for key in ("scan_topic", "odom_topic", "command_topic"):
        value = config[key]
        if key == "command_topic" and not value and not enable_motion:
            continue
        if not isinstance(value, str) or not re.fullmatch(r"(/[A-Za-z_][A-Za-z0-9_]*)+", value):
            raise ValueError(f"Set {key} to an absolute ROS topic.")
    if config["scan_topic"] in {"/odom", INPUT_COMMAND} or config["odom_topic"] in {
        "/scan", INPUT_COMMAND, config["scan_topic"],
    }:
        raise ValueError("Scan, odometry and command topics must be distinct.")
    if config["command_topic"] in {
        INPUT_COMMAND, "/cmd_vel", "/cmd_vel_nav", "/cmd_vel_smoothed", "/scan", "/odom",
        config["scan_topic"], config["odom_topic"],
    }:
        raise ValueError("Set command_topic to the robot driver's separate input topic.")
    for key in ("base_frame", "odom_frame"):
        if not isinstance(config[key], str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_/]*", config[key]):
            raise ValueError(f"Set {key} to the corresponding hardware TF frame.")
    if config["base_frame"] == config["odom_frame"] or "map" in (
        config["base_frame"], config["odom_frame"],
    ):
        raise ValueError("The map, odometry and base frames must be distinct.")
    if config["command_type"] not in {"Twist", "TwistStamped"}:
        raise ValueError("Set command_type to Twist or TwistStamped.")
    for key, maximum in (("length_m", 10.), ("width_m", 10.),
                         ("max_linear_mps", .3), ("max_angular_radps", .6)):
        value = config[key]
        if type(value) not in (int, float) or not 0 < value <= maximum:
            raise ValueError(f"Set {key} between 0 and {maximum}.")
    return config


class HardwareAdapter(Node):
    def __init__(self, config, enable_motion):
        super().__init__("s20_moma_hardware")
        self.config = config
        self.scan_frame = None
        self.scan_at = self.odom_at = self.command_at = -math.inf
        self.mapping = self.moving = self.nav_ready = False
        self.startup = None
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        if config["urdf_file"]:
            publish_description(self, config["urdf_file"], config["base_frame"])
        self.scan_pub = self.create_publisher(LaserScan, "/scan", qos_profile_sensor_data) if config["scan_topic"] != "/scan" else None
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10) if config["odom_topic"] != "/odom" else None
        self.create_subscription(LaserScan, config["scan_topic"], self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, config["odom_topic"], self.on_odom, qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid, "/map", self.on_map,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.lifecycle = self.create_client(ManageLifecycleNodes, "/lifecycle_manager_navigation/manage_nodes")
        self.command_type = TwistStamped if config["command_type"] == "TwistStamped" else Twist
        self.command_pub = self.create_publisher(self.command_type, config["command_topic"], 1) if enable_motion else None
        if self.command_pub is not None:
            self.create_subscription(Twist, INPUT_COMMAND, self.on_command, qos_profile_sensor_data)
        self.create_timer(.05, self.update)
        self.get_logger().info("Hardware velocity output enabled." if enable_motion else "Monitoring only. No motor commands are published.")

    def on_scan(self, message):
        self.scan_frame = message.header.frame_id
        if self.scan_frame and message.ranges:
            self.scan_at = time.monotonic()
        if self.scan_pub is not None:
            self.scan_pub.publish(message)

    def on_odom(self, message):
        if (message.header.frame_id, message.child_frame_id) != (
            self.config["odom_frame"], self.config["base_frame"],
        ):
            return
        self.odom_at = time.monotonic()
        if self.odom_pub is not None:
            self.odom_pub.publish(message)

    def on_map(self, message):
        self.mapping = message.header.frame_id == "map" and bool(message.info.width and message.info.height)

    def ready(self, now):
        base = self.config["base_frame"]
        return (self.mapping and self.scan_frame and now - min(self.scan_at, self.odom_at) <= SENSOR_TIMEOUT
                and self.buffer.can_transform(base, self.scan_frame, Time())
                and self.buffer.can_transform("map", base, Time()))

    def publish(self, linear, angular):
        twist = Twist()
        twist.linear.x, twist.angular.z = linear, angular
        if self.command_type is TwistStamped:
            message = TwistStamped()
            message.header.frame_id = self.config["base_frame"]
            message.header.stamp = self.get_clock().now().to_msg()
            message.twist = twist
        else:
            message = twist
        self.command_pub.publish(message)
        self.moving = bool(linear or angular)

    def on_command(self, message):
        now = time.monotonic()
        if not self.nav_ready or not self.ready(now) or not all(
            math.isfinite(v) for v in (message.linear.x, message.angular.z)
        ):
            self.stop_motion()
            return
        self.command_at = now
        max_turn = self.config["max_angular_radps"]
        self.publish(max(0., min(self.config["max_linear_mps"], message.linear.x)),
                     max(-max_turn, min(max_turn, message.angular.z)))

    def stop_motion(self):
        if self.moving:
            self.publish(0., 0.)

    def update(self):
        now = time.monotonic()
        ready = self.ready(now)
        if self.moving and (not ready or now - self.command_at > COMMAND_TIMEOUT):
            self.stop_motion()
        if ready and self.startup is None and self.lifecycle.service_is_ready():
            self.startup = self.lifecycle.call_async(
                ManageLifecycleNodes.Request(command=ManageLifecycleNodes.Request.STARTUP))
            self.startup.add_done_callback(self.on_startup)

    def on_startup(self, result):
        self.nav_ready = result.result().success
        if self.nav_ready:
            self.get_logger().info("Live ROS map, sensor TF and Nav2 ready.")
        else:
            self.get_logger().error("Nav2 activation failed. Check the live sensor frames and launch output.")


def launch_hardware(config_path, config, enable_motion):
    import yaml
    from launch import LaunchDescription, LaunchService
    from launch.actions import ExecuteProcess, IncludeLaunchDescription
    from launch.launch_description_sources import PythonLaunchDescriptionSource
    from launch_ros.actions import Node as LaunchNode
    from launch_slam_nav import NAV, SLAM, materialize

    nav, slam = materialize(config)
    rviz_config = yaml.safe_load((ROOT / "S20-Navigation.rviz").read_text(encoding="utf-8"))
    manager = rviz_config["Visualization Manager"]
    manager["Displays"][0]["Topic"]["Value"] = "/map"
    del manager["Displays"][1]
    for display in manager["Displays"]:
        topic = display.get("Topic", {})
        if topic.get("Value") == "/s20/active_path":
            topic.update(Value="/plan", **{"Durability Policy": "Volatile"})
    for tool in manager["Tools"]:
        if tool["Class"] == "rviz_default_plugins/SetGoal":
            tool["Topic"]["Value"] = "/goal_pose"
        elif tool["Class"] == "rviz_default_plugins/SetInitialPose":
            tool["Topic"]["Value"] = "/initialpose"
    manager["Views"]["Saved"][0]["Target Frame"] = config["base_frame"]
    rviz_file = nav.with_name("Hardware.rviz")
    rviz_file.write_text(yaml.safe_dump(rviz_config), encoding="utf-8")
    adapter = [sys.executable, __file__, str(config_path), "--adapter"]
    if enable_motion:
        adapter.append("--enable-motion")
    launch = LaunchService()
    launch.include_launch_description(LaunchDescription([
        ExecuteProcess(cmd=adapter, output="screen"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(SLAM / "launch/online_async_launch.py")),
            launch_arguments={"slam_params_file": str(slam), "use_sim_time": "false", "autostart": "true"}.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(NAV / "launch/navigation_launch.py")),
            launch_arguments={"params_file": str(nav), "use_sim_time": "false",
                              "autostart": "false", "use_composition": "False"}.items(),
        ),
        LaunchNode(package="rviz2", executable="rviz2", arguments=["-d", str(rviz_file)], output="screen"),
    ]))
    return launch.run()


def probe_topics(seconds=4.):
    """Return the live topic graph for the profile editor."""
    rclpy.init(args=[])
    node = Node("s20_interface_discovery")
    try:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
        topics = [{"topic": name, "types": types,
                   "publishers": node.count_publishers(name),
                   "subscribers": node.count_subscribers(name)}
                  for name, types in sorted(node.get_topic_names_and_types())]
        print(json.dumps(topics), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--enable-motion", action="store_true")
    parser.add_argument("--probe", action="store_true", help="Print the live ROS topic graph as JSON.")
    parser.add_argument("--adapter", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = load_config(args.config, args.enable_motion)
    os.environ["ROS_DOMAIN_ID"] = str(config["ros_domain_id"])
    os.environ["RMW_IMPLEMENTATION"] = config["rmw_implementation"]
    if args.probe:
        probe_topics()
        return 0
    if not args.adapter:
        return launch_hardware(args.config.resolve(), config, args.enable_motion)
    rclpy.init(args=[])
    node = HardwareAdapter(config, args.enable_motion)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.stop_motion()
            rclpy.shutdown()
        node.destroy_node()


if __name__ == "__main__":
    raise SystemExit(main())

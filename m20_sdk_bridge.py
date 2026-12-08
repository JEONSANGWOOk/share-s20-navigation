"""ROS 2 bridge for the public DEEP Robotics M20 Android SDK control interface."""

import argparse
import ipaddress
import json
import math
import socket
import struct
import time
from datetime import datetime
from queue import Empty

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String

from web_operator import WebOperator


HEADER = struct.Struct("<4sHHB7x")
MAGIC = b"\xeb\x91\xeb\x90"
POSTURES = {"stand": 1, "lie_down": 4, "rl_control": 17, "damping": 2, "release_damping": -2}
GAITS = {"flat": 0x1001, "stairs": 0x1003}
MODES = {"manual": 0, "navigation": 1, "assist": 2}
CHARGE = {"charge_start": (1, (0,)), "charge_finish": (0, (2, 5)),
          "charge_reset": (2, (4, 0x1000)), "charge_cancel": (3, (1,)), "charge_stop_exit": (4, (3,))}


def packet(sequence, category, command, items):
    payload = json.dumps({"PatrolDevice": {"Type": category, "Command": command,
                         "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Items": items}},
                         separators=(",", ":")).encode()
    return HEADER.pack(MAGIC, len(payload), sequence % 65536, 1) + payload


def unpack(data):
    if len(data) < HEADER.size:
        return None
    magic, length, _, protocol = HEADER.unpack_from(data)
    if magic != MAGIC or protocol != 1 or length != len(data) - HEADER.size:
        return None
    try:
        device = json.loads(data[HEADER.size:]).get("PatrolDevice")
    except (ValueError, AttributeError):
        return None
    return device if isinstance(device, dict) else None


class M20SDKBridge(Node):
    def __init__(self, host, port, allow_control):
        super().__init__("s20_m20_sdk_bridge")
        self.panel = WebOperator(oem=True)
        self.link = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.link.connect((host, port))
        self.link.setblocking(False)
        self.allow_control = allow_control
        self.sequence = 0
        self.heartbeat_at = self.basic_at = -math.inf
        self.heartbeat_sent = self.status_sent = -math.inf
        self.basic = {}
        self.telemetry = {}
        self.ros_controller = {}
        self.ros_controller_at = -math.inf
        self.result = "Monitoring manufacturer SDK"
        self.axes = None
        self.axes_at = -math.inf
        self.axes_sent = -math.inf
        self.axes_active = False
        self.status_pub = self.create_publisher(String, "/s20/m20_sdk/status", 10)
        self.create_subscription(String, "/s20/m20_sdk/command", lambda msg: self.handle_command(msg.data), 10)
        self.create_subscription(Twist, "/s20/m20_sdk/joystick", self.joystick, 10)
        try:
            from drdds.msg import RobotStatus
        except ImportError:
            self.get_logger().info("Install the upstream drdds overlay to display native ROS controller status.")
        else:
            self.create_subscription(RobotStatus, "/rl_deploy/status", self.controller_status,
                                     qos_profile_sensor_data)
        self.create_timer(.04, self.step)

    def controller_status(self, msg):
        self.ros_controller_at = time.monotonic()
        self.ros_controller = {"state": msg.current_state, "requested": msg.requested_state,
                               "source": msg.command_source, "timed_out": msg.command_timed_out,
                               "telemetry_fresh": msg.telemetry_fresh}

    def send(self, category, command, items):
        self.sequence += 1
        try:
            self.link.send(packet(self.sequence, category, command, items))
        except OSError as error:
            self.result = f"UDP error: {error}"
            return False
        return True

    def connected(self, now):
        return now - self.heartbeat_at < 1. and now - self.basic_at < 1.

    def allowed_actions(self, now):
        if not self.connected(now) or not self.allow_control or self.basic.get("HES") != 0:
            return []
        state = self.basic.get("Charge")
        actions = [name for name, (_, states) in CHARGE.items() if state in states]
        if state == 0:
            actions += list(POSTURES) + list(MODES) + ["front_on", "front_off", "rear_on", "rear_off"]
            if self.basic.get("MotionState") == 17:
                actions += list(GAITS)
        return actions

    def handle_command(self, name):
        if not isinstance(name, str) or name not in self.allowed_actions(time.monotonic()):
            self.result = "Command blocked by SDK state or controls disabled"
            return
        if name in CHARGE:
            request = (2, 24, {"Charge": CHARGE[name][0]})
        elif name in POSTURES:
            request = (2, 22, {"MotionParam": POSTURES[name]})
        elif name in GAITS:
            request = (2, 23, {"GaitParam": GAITS[name]})
        elif name in MODES:
            request = (1101, 5, {"Mode": MODES[name]})
        else:
            field, value = name.split("_")
            request = (1101, 2, {"Front" if field == "front" else "Back": int(value == "on")})
        if self.send(*request):
            self.result = f"Sent {name}; waiting for robot status"

    def joystick(self, msg):
        values = (msg.linear.x, msg.linear.y, msg.angular.z)
        if not all(math.isfinite(value) and abs(value) <= 1. for value in values):
            return
        self.axes = values
        self.axes_at = time.monotonic()

    def step(self):
        now = time.monotonic()
        for _ in range(32):
            try:
                data = self.link.recv(65535)
            except OSError:
                break
            device = unpack(data)
            if device is None:
                continue
            key = device.get("Type"), device.get("Command")
            items = device.get("Items")
            if key == (100, 100):
                self.heartbeat_at = now
            if key == (1002, 3):
                self.telemetry["errors"] = items
            elif isinstance(items, dict):
                basic = items.get("BasicStatus")
                if isinstance(basic, dict):
                    self.basic = basic
                    self.basic_at = now
                for vendor, name in (("BatteryList", "batteries"), ("BatteryStatus", "battery"),
                                     ("MotionStatus", "motion"), ("MotorStatus", "motors"),
                                     ("DeviceTemperature", "temperature"), ("Led", "lights"),
                                     ("DevEnable", "devices"), ("CPU", "cpu")):
                    if vendor in items:
                        value = items[vendor]
                        if isinstance(value, str):
                            try:
                                value = json.loads(value)
                            except ValueError:
                                pass
                        self.telemetry[name] = value
        if now - self.heartbeat_sent >= .20:
            self.heartbeat_sent = now
            self.send(100, 100, {})
        for _ in range(8):
            try:
                request = self.panel.commands.get_nowait()
            except Empty:
                break
            if request["action"] == "oem":
                self.handle_command(request.get("command"))
        if now - self.axes_sent >= .075:
            can_jog = (self.connected(now) and self.allow_control and self.basic.get("HES") == 0
                       and self.basic.get("MotionState") == 17 and self.basic.get("Charge") == 0
                       and self.basic.get("ControlUsageMode") == 0)
            moving = can_jog and self.axes is not None and now - self.axes_at <= .20
            if moving or self.axes_active:
                x, y, yaw = self.axes if moving else (0., 0., 0.)
                self.send(2, 21, {"X": round(x, 2), "Y": round(y, 2), "Z": 0.,
                                  "Yaw": round(yaw, 2), "Roll": 0., "Pitch": 0.})
                self.axes_sent = now
            self.axes_active = moving
        if now - self.status_sent >= .20:
            self.status_sent = now
            status = json.dumps({"connected": self.connected(now), "controls": self.allow_control,
                                 "basic": self.basic, "telemetry": self.telemetry, "result": self.result,
                                 "ros_controller": self.ros_controller if now - self.ros_controller_at < 1. else {},
                                 "allowed": self.allowed_actions(now)})
            self.panel.state = status.encode()
            self.status_pub.publish(String(data=status))

    def close(self):
        if self.axes_active:
            self.send(2, 21, {"X": 0., "Y": 0., "Z": 0., "Yaw": 0., "Roll": 0., "Pitch": 0.})
        self.link.close()
        self.panel.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=ipaddress.IPv4Address)
    parser.add_argument("--port", type=int, choices=range(1, 65536), metavar="PORT", default=30000)
    parser.add_argument("--allow-control", action="store_true")
    args = parser.parse_args()
    rclpy.init()
    node = M20SDKBridge(str(args.host), args.port, args.allow_control)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

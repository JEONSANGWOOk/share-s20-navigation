"""Publish a portable URDF for RViz without duplicating the robot's TF."""
from pathlib import Path
import xml.etree.ElementTree as ET

from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parent
MOMA_URDF = ROOT / "moma_description" / "moma.urdf"


def description_xml(urdf, base_frame):
    robot = ET.parse(urdf).getroot()
    if robot.tag != "robot":
        raise ValueError(f"Expected a URDF robot in {urdf}")
    if urdf.resolve() == MOMA_URDF and base_frame != "base_link":
        robot.find("./link[@name='base_link']").set("name", base_frame)
        robot.find("./joint[@name='laser_mount']/parent").set("link", base_frame)
    for mesh in robot.iter("mesh"):
        filename = mesh.get("filename", "")
        prefix = "package://s20_moma_description/"
        if filename.startswith(prefix):
            asset = MOMA_URDF.parent / filename[len(prefix):]
        elif filename and "://" not in filename:
            asset = urdf.parent / filename
        else:
            continue
        mesh.set("filename", asset.resolve(strict=True).as_uri())
    return ET.tostring(robot, encoding="unicode")


def publish_description(node, path, base_frame="base_link"):
    xml = description_xml(Path(path).resolve(), base_frame)
    publisher = node.create_publisher(
        String, "/s20/robot_description", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    publisher.publish(String(data=xml))
    return publisher

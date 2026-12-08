"""Publish a portable URDF for RViz without duplicating the robot's TF."""
from pathlib import Path
import math
import xml.etree.ElementTree as ET

from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from robot_profile import M20_URDF, m20_meshes, m20_visuals

ROOT = Path(__file__).resolve().parent
MOMA_URDF = ROOT / "moma_description" / "moma.urdf"


def description_xml(urdf, base_frame, *, articulated=False):
    if urdf.resolve() == M20_URDF and not articulated:
        robot = ET.Element("robot", name="Lynx_M20")
        body = ET.SubElement(robot, "link", name=base_frame)
        offset, _ = m20_meshes()
        for name, asset, transform in m20_visuals():
            x, y, z = transform[:3, 3]
            roll = math.atan2(transform[2, 1], transform[2, 2])
            pitch = math.asin(max(-1., min(1., -transform[2, 0])))
            yaw = math.atan2(transform[1, 0], transform[0, 0])
            visual = ET.SubElement(body, "visual")
            ET.SubElement(visual, "origin", xyz=f"{x} {y} {z + offset}", rpy=f"{roll} {pitch} {yaw}")
            ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", filename=asset.as_uri())
            wheel = "wheel" in name
            material = ET.SubElement(visual, "material", name="wheel" if wheel else "body")
            ET.SubElement(material, "color", rgba=".19 .21 .23 1" if wheel else ".68 .72 .75 1")
        return ET.tostring(robot, encoding="unicode")
    robot = ET.parse(urdf).getroot()
    if robot.tag != "robot":
        raise ValueError(f"Expected a URDF robot in {urdf}")
    if urdf.resolve() == M20_URDF and articulated:
        robot.find("./link[@name='base_link']").set("name", "m20_body")
        for parent in robot.findall("./joint/parent[@link='base_link']"):
            parent.set("link", "m20_body")
        ET.SubElement(robot, "link", name=base_frame)
        joint = ET.SubElement(robot, "joint", name="m20_sim_body", type="floating")
        ET.SubElement(joint, "parent", link=base_frame)
        ET.SubElement(joint, "child", link="m20_body")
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


def publish_description(node, path, base_frame="base_link", *, articulated=False):
    xml = description_xml(Path(path).resolve(), base_frame, articulated=articulated)
    publisher = node.create_publisher(
        String, "/s20/robot_description", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    publisher.publish(String(data=xml))
    return publisher

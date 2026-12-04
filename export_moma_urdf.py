"""Export the simulator's stowed MoMa display mesh to a ROS URDF."""
from collections import defaultdict
from pathlib import Path
import struct
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".vendor"))
from pxr import Gf, Usd, UsdGeom


def export():
    stage = Usd.Stage.Open(str(ROOT / "MoMa.usdc"))
    output = ROOT / "moma_description"
    (output / "meshes").mkdir(parents=True, exist_ok=True)
    triangles = defaultdict(list)
    cache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        color = tuple(round(255 * value) for value in mesh.GetDisplayColorAttr().Get()[0])
        transform = cache.GetLocalToWorldTransform(prim)
        points = [transform.Transform(Gf.Vec3d(point)) for point in mesh.GetPointsAttr().Get()]
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        offset = 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            face = [points[index] for index in indices[offset:offset + count]]
            for i in range(1, count - 1):
                first, second, third = face[0], face[i], face[i + 1]
                normal = Gf.Cross(second - first, third - first).GetNormalized()
                triangles[color].append(struct.pack("<12fH", *normal, *first, *second, *third, 0))
            offset += count
    robot = ET.Element("robot", name="seer_sba400eu_fr5_stowed")
    link = ET.SubElement(robot, "link", name="base_link")
    for color, faces in sorted(triangles.items()):
        name = "".join(f"{channel:02x}" for channel in color)
        filename = f"moma_{name}.stl"
        (output / "meshes" / filename).write_bytes(b"MoMa".ljust(80, b"\0") + struct.pack("<I", len(faces)) + b"".join(faces))
        visual = ET.SubElement(link, "visual", name=f"visual_{name}")
        geometry = ET.SubElement(visual, "geometry")
        ET.SubElement(geometry, "mesh", filename=f"package://s20_moma_description/meshes/{filename}")
        material = ET.SubElement(visual, "material", name=f"color_{name}")
        ET.SubElement(material, "color", rgba=" ".join([*(f"{channel / 255:.6f}" for channel in color), "1"]))
    ET.SubElement(robot, "link", name="laser")
    joint = ET.SubElement(robot, "joint", name="laser_mount", type="fixed")
    ET.SubElement(joint, "parent", link="base_link")
    ET.SubElement(joint, "child", link="laser")
    ET.SubElement(joint, "origin", xyz="0 0 0.35", rpy="0 0 0")
    ET.indent(robot)
    ET.ElementTree(robot).write(output / "moma.urdf", encoding="utf-8", xml_declaration=True)
    print(f"Exported {sum(map(len, triangles.values()))} triangles into {len(triangles)} color meshes.")


if __name__ == "__main__":
    export()

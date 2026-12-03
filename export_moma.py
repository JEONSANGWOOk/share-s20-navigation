"""Export the MoMa project's existing URDF visuals to a standalone USD asset."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
MOMA = Path("D:/MOMA")
sys.path[:0] = [str(ROOT / ".vendor"), str(MOMA)]
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, Vt
from seer_control.geometry3d import RobotDescription, multiply, point, transform

source = MOMA / "models/seer_sba400eu_description/urdf/mobile_manipulator.urdf"
robot = RobotDescription.load(source)
stage = Usd.Stage.CreateNew(str(ROOT / "MoMa.usdc"))
model = UsdGeom.Xform.Define(stage, "/MoMa")
stage.SetDefaultPrim(model.GetPrim())
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1)
all_points = []


def export_visuals(asset, prefix, poses):
    for link, pose in poses.items():
        for i, (faces, local, color) in enumerate(asset.links[link]):
            faces = asset.full_visuals.get((link, i), faces)
            if not faces:
                continue
            matrix = multiply(pose, local)
            points = np.array([point(matrix, value) for face in faces for value in face], dtype=np.float32)
            all_points.append(points)
            mesh = UsdGeom.Mesh.Define(stage, f"/MoMa/{prefix}_{Tf.MakeValidIdentifier(link)}_{i}")
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
            mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(points), dtype=np.int32)))
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateDoubleSidedAttr(True)
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*(int(color[i:i+2], 16) / 255 for i in (1, 3, 5)))])
            mesh.CreateExtentAttr([Gf.Vec3f(*map(float, p)) for p in (points.min(axis=0), points.max(axis=0))])


export_visuals(robot, "Base", robot.link_transforms({}))
arm = RobotDescription.load(MOMA / "examples/fairino_fr5.urdf")
stow = [0., -1.57, 1.57, -1.57, -1.57, 0.]
positions = {joint["name"]: value for joint, value in zip(arm.movable(), stow)}
export_visuals(arm, "Arm", arm.link_transforms(positions, transform((.34, 0, .626))))
points = np.concatenate(all_points)
minimum, maximum = points.min(axis=0), points.max(axis=0)
radius = np.linalg.norm(points[:, :2], axis=1).max()
stage.GetRootLayer().Save()
info = dict(name=robot.name, min=minimum.tolist(), max=maximum.tolist(), clearance=float(radius) + .04)
(ROOT / "moma_dimensions.json").write_text(json.dumps(info, indent=2))
print(info)

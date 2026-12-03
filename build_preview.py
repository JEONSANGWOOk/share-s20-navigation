"""Build an Isaac Sim USD preview of the scan and planned robot motion."""
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / ".vendor"))
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

PROJECT = Path.home() / "Documents/SHARE/share-pointclouds-studio/Project_2026-12-01_13-48-47"
SOURCE = next(PROJECT.glob("*_mesh01/glb/Model.glb"))
ROUTE = json.loads((ROOT / "route.json").read_text())
DTYPES = {5125: "<u4", 5123: "<u2", 5126: "<f4"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}


def read_glb():
    with SOURCE.open("rb") as stream:
        if stream.read(4) != b"glTF":
            raise ValueError("Expected GLB")
        stream.seek(12)
        length, kind = struct.unpack("<I4s", stream.read(8))
        if kind != b"JSON":
            raise ValueError("GLB JSON chunk missing")
        header = json.loads(stream.read(length))
        length, kind = struct.unpack("<I4s", stream.read(8))
        if kind != b"BIN\x00":
            raise ValueError("GLB binary chunk missing")
        return header, stream.read(length)


def read_accessor(header, binary, index):
    spec = header["accessors"][index]
    view = header["bufferViews"][spec["bufferView"]]
    dtype = np.dtype(DTYPES[spec["componentType"]])
    width = WIDTHS[spec["type"]]
    return np.ndarray(
        (spec["count"], width),
        dtype=dtype,
        buffer=binary,
        offset=view.get("byteOffset", 0) + spec.get("byteOffset", 0),
        strides=(view.get("byteStride", dtype.itemsize * width), dtype.itemsize),
    )


def material(stage, header, binary, index):
    info = header["materials"][index]["pbrMetallicRoughness"]
    texture = header["textures"][info["baseColorTexture"]["index"]]
    image = header["images"][texture["source"]]
    view = header["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    texture_path = f"textures/texture_{index:03d}.jpg"
    (ROOT / texture_path).write_bytes(binary[start:start + view["byteLength"]])
    base = f"/World/Looks/Texture_{index:03d}"
    look = UsdShade.Material.Define(stage, base)
    shader = UsdShade.Shader.Define(stage, base + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    image_shader = UsdShade.Shader.Define(stage, base + "/Image")
    image_shader.CreateIdAttr("UsdUVTexture")
    image_shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + texture_path))
    image_shader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    uv = UsdShade.Shader.Define(stage, base + "/Coordinates")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    image_shader.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    )
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        image_shader.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    )
    look.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return look


def scan(stage):
    header, binary = read_glb()
    (ROOT / "textures").mkdir(exist_ok=True)
    UsdGeom.Scope.Define(stage, "/World/Looks")
    UsdGeom.Xform.Define(stage, "/World/Scan")
    count = 0
    for mesh in header["meshes"]:
        for primitive in mesh["primitives"]:
            index = primitive["material"]
            positions = read_accessor(header, binary, primitive["attributes"]["POSITION"])
            faces = read_accessor(header, binary, primitive["indices"]).reshape(-1, 3)
            if not len(faces):
                continue
            used, indices = np.unique(faces, return_inverse=True)
            points = np.ascontiguousarray(positions[used])
            uv = read_accessor(header, binary, primitive["attributes"]["TEXCOORD_0"])[used].copy()
            uv[:, 1] = 1 - uv[:, 1]
            mesh_prim = UsdGeom.Mesh.Define(stage, f"/World/Scan/Part_{index:03d}")
            mesh_prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
            mesh_prim.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
            mesh_prim.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.ravel().astype(np.int32)))
            mesh_prim.CreateExtentAttr([Gf.Vec3f(*map(float, p)) for p in (points.min(axis=0), points.max(axis=0))])
            mesh_prim.CreateDoubleSidedAttr(True)
            mesh_prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            UsdGeom.PrimvarsAPI(mesh_prim).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
            ).Set(Vt.Vec2fArray.FromNumpy(uv))
            UsdShade.MaterialBindingAPI.Apply(mesh_prim.GetPrim()).Bind(material(stage, header, binary, index))
            count += len(faces)
    if not count:
        raise RuntimeError("No triangles found in the scan")
    return count


def box(stage, path, xyz, scale, color):
    obj = UsdGeom.Cube.Define(stage, path)
    obj.CreateSizeAttr(1)
    obj.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    obj.AddScaleOp().Set(Gf.Vec3f(*scale))
    obj.CreateDisplayColorAttr([Gf.Vec3f(*color)])


def robot(stage):
    route = np.asarray(ROUTE["points"])
    floor = ROUTE["floor"]
    model = UsdGeom.Xform.Define(stage, "/World/Robot")
    translate = model.AddTranslateOp()
    turn = model.AddRotateZOp()
    box(stage, "/World/Robot/Chassis", (0, 0, .135), (.32, .24, .13), (.95, .35, .05))
    box(stage, "/World/Robot/Sensor", (.06, 0, .24), (.095, .09, .075), (.08, .12, .17))
    camera = UsdGeom.Camera.Define(stage, "/World/Robot/FollowRobot")
    camera.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
    camera.CreateHorizontalApertureAttr(32)
    camera.CreateVerticalApertureAttr(24)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.35, 2.25))
    camera.AddTranslateOp().Set(Gf.Vec3d(.25, 0, 1.85))
    for name, y in (("LeftWheel", .145), ("RightWheel", -.145)):
        wheel = UsdGeom.Cylinder.Define(stage, "/World/Robot/" + name)
        wheel.CreateAxisAttr("Y")
        wheel.CreateRadiusAttr(.065)
        wheel.CreateHeightAttr(.05)
        wheel.AddTranslateOp().Set(Gf.Vec3d(0, y, .065))
        wheel.CreateDisplayColorAttr([Gf.Vec3f(.04, .05, .06)])
    arrows = np.diff(route, axis=0)
    angles = np.unwrap(np.arctan2(arrows[:, 1], arrows[:, 0]))
    frame = 0.0

    def pose(i, angle):
        x, y = route[i]
        translate.Set(Gf.Vec3d(x, y, floor), frame)
        turn.Set(math.degrees(angle), frame)

    translate.Set(Gf.Vec3d(*route[0], floor))
    turn.Set(math.degrees(angles[0]))
    pose(0, angles[0])
    for i, angle in enumerate(angles):
        if i:
            delta = abs(angle - angles[i - 1])
            if delta:
                frame += delta / 1.8 * 30
                pose(i, angle)
        frame += np.linalg.norm(arrows[i]) / .35 * 30
        pose(i + 1, angle)
    stage.SetEndTimeCode(frame + 30)
    line = UsdGeom.BasisCurves.Define(stage, "/World/PlannedRoute")
    line.CreateTypeAttr(UsdGeom.Tokens.linear)
    line.CreatePointsAttr([Gf.Vec3f(x, y, floor + .04) for x, y in route])
    line.CreateCurveVertexCountsAttr([len(route)])
    line.CreateWidthsAttr([.027])
    line.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    line.CreateDisplayColorAttr([Gf.Vec3f(.04, .85, .95)])
    box(stage, "/World/Goal", (*route[-1], floor + .045), (.24, .24, .07), (.18, .95, .28))


def main():
    stage = Usd.Stage.CreateNew(str(ROOT / "S20_navigation_follow.usdc"))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(30)
    stage.SetFramesPerSecond(30)
    stage.SetStartTimeCode(0)
    triangles = scan(stage)
    robot(stage)
    light = UsdLux.DomeLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(1000)
    scan_range = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(
        stage.GetPrimAtPath("/World/Scan")
    ).ComputeAlignedRange()
    center = scan_range.GetMidpoint()
    size = scan_range.GetSize()
    overview = UsdGeom.Camera.Define(stage, "/World/Overview")
    overview.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
    overview.CreateHorizontalApertureAttr(max(size[0], size[1]) * 15)
    overview.CreateVerticalApertureAttr(max(size[0], size[1]) * 12)
    overview_view = Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(center[0], center[1], scan_range.GetMax()[2] + 45),
        center,
        Gf.Vec3d(0, 1, 0),
    )
    overview.AddTransformOp().Set(overview_view.GetInverse())
    camera = UsdGeom.Camera.Define(stage, "/World/RouteView")
    view = Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(4.3, -1.41, 1.55), Gf.Vec3d(0.6, 0.75, .1), Gf.Vec3d(0, 0, 1)
    )
    camera.AddTransformOp().Set(view.GetInverse())
    stage.GetRootLayer().Save()
    print(f"USD saved: {triangles:,} textured triangles, {ROUTE['distance']:.2f} m route")


if __name__ == "__main__":
    main()

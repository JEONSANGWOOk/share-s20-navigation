"""Select the local robot model shared by Isaac Sim and ROS 2."""

import json
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile


ROOT = Path(__file__).resolve().parent
M20_DIR = ROOT / ".vendor" / "m20"
M20_URDF = M20_DIR / "M20_urdf" / "urdf" / "M20.urdf"
M20_MJCF = M20_DIR / "M20_mjcf" / "mjcf" / "M20.xml"
SDK_COMMIT = "aebe93a7db39ecfec01af40ba269b8456b733d94"
POLICY_SHA256 = "031e24ddd85c6383483391c97e00f88323445272f4a3a4a276f0457dc3b65d33"


def robot_name():
    return os.environ.get("S20_ROBOT", "moma").strip().lower()


def dimensions():
    if robot_name() == "m20":
        return {"min": [-.44, -.26, 0.], "max": [.44, .26, .68]}
    return json.loads((ROOT / "moma_dimensions.json").read_text())


def half_extents(narrow=False):
    if robot_name() == "m20":
        return (.452, .272) if narrow else (.473, .293)
    return (.4825, .3187) if narrow else (.52, .35)


def laser_height():
    return .45 if robot_name() == "m20" else .35


def footprint(narrow=False):
    x, y = half_extents(narrow)
    return json.dumps([[x, y], [x, -y], [-x, -y], [-x, y]])


def m20_assets_ready():
    if not M20_URDF.is_file() or not M20_MJCF.is_file() or not (M20_DIR / "LICENSE.txt").is_file():
        return False
    return all((M20_URDF.parent / mesh.attrib["filename"]).is_file()
               for mesh in ET.parse(M20_URDF).iter("mesh"))


def prepare_m20(archive):
    if m20_assets_ready():
        return
    with zipfile.ZipFile(archive) as source:
        members = source.namelist()
        suffix = "M20/M20_urdf/urdf/M20.urdf"
        entry = next((name for name in members if name.endswith(suffix)), None)
        if entry is None:
            raise ValueError("The ZIP does not contain the DEEP Robotics M20 URDF.")
        prefix = entry[:-len(suffix)]
        for member in source.infolist():
            if member.is_dir() or not member.filename.startswith(prefix):
                continue
            name = member.filename[len(prefix):]
            if name != "LICENSE.txt" and not name.startswith(("M20/M20_urdf/", "M20/M20_mjcf/")):
                continue
            relative = name.removeprefix("M20/")
            parts = PurePosixPath(relative).parts
            if not parts or any(p in {"..", "/"} or "\\" in p or ":" in p for p in parts):
                raise ValueError("Invalid M20 model path in ZIP.")
            target = M20_DIR.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as raw, target.open("wb") as output:
                shutil.copyfileobj(raw, output)
    if not m20_assets_ready():
        raise ValueError("The M20 ZIP is missing its URDF meshes or license.")


def prepare_selected_robot():
    if robot_name() == "m20":
        try:
            prepare_m20(Path(os.environ.get("S20_M20_ARCHIVE", ROOT.parent / "m20_ws.zip")))
        except (zipfile.BadZipFile, ET.ParseError) as error:
            raise ValueError(f"Invalid M20 model archive: {error}") from error


def prepare_m20_dynamics():
    if robot_name() != "m20":
        return
    packages = ROOT / ".vendor" / "m20-physics"
    if not all((packages / name / "__init__.py").is_file() for name in ("mujoco", "onnxruntime")):
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(packages),
                        "mujoco==3.3.7", "onnxruntime==1.32.0"], check=True)
    policy = M20_DIR / "policy.onnx"
    if policy.is_file() and hashlib.sha256(policy.read_bytes()).hexdigest() == POLICY_SHA256:
        return
    sdk = ROOT / ".vendor" / "m20-sdk"
    if not (sdk / ".git").is_dir():
        subprocess.run(["git", "clone", "--no-checkout", "--depth", "1", "--filter=blob:none",
                        "https://github.com/DeepRoboticsLab/sdk_deploy.git", str(sdk)], check=True)
    git = ["git", "-C", str(sdk)]
    if subprocess.run([*git, "cat-file", "-e", f"{SDK_COMMIT}^{{commit}}"],
                      stderr=subprocess.DEVNULL).returncode:
        subprocess.run([*git, "fetch", "--depth", "1", "origin", SDK_COMMIT], check=True)
    payload = subprocess.check_output([*git, "show", f"{SDK_COMMIT}:src/M20_sdk_deploy/policy/policy.onnx"])
    if hashlib.sha256(payload).hexdigest() != POLICY_SHA256:
        raise ValueError("DEEP Robotics M20 policy checksum does not match.")
    policy.write_bytes(payload)


def navigation_footprints():
    import numpy as np

    if robot_name() == "m20":
        from plan_route import footprint_maps

        floor = np.load(ROOT / "nav_floor_support.npy")
        obstacles = np.load(ROOT / "lidar_obstacles.npy")
        return footprint_maps(floor, obstacles, dimensions()), footprint_maps(floor, obstacles, dimensions(), .012)
    return np.load(ROOT / "oriented.npy"), np.load(ROOT / "oriented_narrow.npy")


def m20_visuals():
    """Base-relative visual transforms for the OEM URDF's neutral joint pose."""
    import numpy as np

    def origin(element):
        result = np.eye(4)
        if element is not None:
            result[:3, 3] = [float(v) for v in element.get("xyz", "0 0 0").split()]
            a, b, c = [float(v) for v in element.get("rpy", "0 0 0").split()]
            ca, cb, cc = np.cos([a, b, c])
            sa, sb, sc = np.sin([a, b, c])
            result[:3, :3] = [[cc*cb, cc*sb*sa-sc*ca, cc*sb*ca+sc*sa],
                              [sc*cb, sc*sb*sa+cc*ca, sc*sb*ca-cc*sa], [-sb, cb*sa, cb*ca]]
        return result

    robot = ET.parse(M20_URDF).getroot()
    children = {}
    for joint in robot.findall("joint"):
        children.setdefault(joint.find("parent").attrib["link"], []).append(joint)
    frames = {"base_link": np.eye(4)}
    pending = ["base_link"]
    while pending:
        parent = pending.pop()
        for joint in children.get(parent, []):
            child = joint.find("child").attrib["link"]
            frames[child] = frames[parent] @ origin(joint.find("origin"))
            pending.append(child)
    visuals = []
    for link in robot.findall("link"):
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is not None:
                asset = (M20_URDF.parent / mesh.attrib["filename"]).resolve(strict=True)
                matrix = frames[link.attrib["name"]] @ origin(visual.find("origin"))
                visuals.append((link.attrib["name"], asset, matrix))
    return visuals


def m20_meshes():
    """Yield triplets of vertices in the same ground-relative frame as the simulator."""
    import numpy as np

    meshes = []
    for name, path, transform in m20_visuals():
        triangles = stl_triangles(path)
        meshes.append((name, triangles @ transform[:3, :3].T + transform[:3, 3]))
    offset = -min(points[:, 2].min() for _, points in meshes)
    return offset, [(name, points + [0., 0., offset]) for name, points in meshes]


def stl_triangles(path):
    import numpy as np

    dtype = np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("flags", "<u2")])
    data = path.read_bytes()
    count = int.from_bytes(data[80:84], "little")
    if not count or len(data) != 84 + count * dtype.itemsize:
        raise ValueError(f"Expected a binary STL in {path.name}")
    return np.frombuffer(data, dtype=dtype, offset=84)["points"].reshape(-1, 3)

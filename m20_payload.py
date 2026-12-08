"""M20 product finish and a simulated two-axis inspection camera."""

import numpy as np
from pxr import Gf, Usd, UsdGeom


def product_colors(name, vertices):
    """Approximate the standard M20 finish shown in the manufacturer's photos."""
    silver = (.60, .61, .64)
    graphite = (.085, .113, .144)
    rubber = (.022, .024, .026)
    centers = vertices.reshape(-1, 3, 3).mean(axis=1)
    colors = np.tile(graphite, (len(centers), 1)).astype(np.float32)
    x, y, z = centers.T
    if name == "base_link":
        colors[(abs(x) < .31) & ((z > .052) | (abs(y) > .105))] = silver
        side_panel = (abs(x) < .21) & (abs(y) > .10) & (abs(z) < .045)
        colors[side_panel] = graphite
    elif name.endswith("_hipy") and name.startswith("f"):
        colors[(abs(y) > .10) | (z < -.06)] = silver
    elif name.endswith("_wheel"):
        radius = np.hypot(x, z)
        colors[radius > .062] = rubber
        if name.startswith("f"):
            colors[(radius < .047) & (abs(y) > .013)] = silver
    return colors


class PanTiltCamera:
    def __init__(self, stage, parent):
        self.stage = stage
        root = f"{parent}/PanTiltUnit"
        mount = UsdGeom.Xform.Define(stage, root)
        mount.AddTranslateOp().Set(Gf.Vec3d(.06, 0, .083))
        pan = UsdGeom.Xform.Define(stage, f"{root}/Pan")
        pan.AddTranslateOp().Set(Gf.Vec3d(0, 0, .036))
        self.pan_op = pan.AddRotateZOp()
        tilt = UsdGeom.Xform.Define(stage, f"{root}/Pan/Tilt")
        tilt.AddTranslateOp().Set(Gf.Vec3d(0, 0, .074))
        self.tilt_op = tilt.AddRotateYOp()

        def box(path, position, size, color):
            cube = UsdGeom.Cube.Define(stage, f"{root}/{path}")
            cube.CreateSizeAttr(1.)
            cube.AddTranslateOp().Set(Gf.Vec3d(*position))
            cube.AddScaleOp().Set(Gf.Vec3f(*size))
            cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])

        graphite = (.073, .085, .103)
        box("Mount", (0, 0, .016), (.15, .13, .035), graphite)
        box("Pan/Turntable", (0, 0, .014), (.11, .12, .033), (.12, .14, .16))
        for side in (-1, 1):
            box(f"Pan/Support_{'L' if side > 0 else 'R'}", (0, side * .061, .047),
                (.085, .018, .076), graphite)
        box("Pan/Tilt/Housing", (.012, 0, 0), (.112, .10, .074), (.28, .31, .34))
        lens = UsdGeom.Cylinder.Define(stage, f"{root}/Pan/Tilt/Lens")
        lens.CreateAxisAttr("X")
        lens.CreateRadiusAttr(.024)
        lens.CreateHeightAttr(.019)
        lens.AddTranslateOp().Set(Gf.Vec3d(.075, 0, 0))
        lens.CreateDisplayColorAttr([Gf.Vec3f(.018, .044, .065)])
        camera = UsdGeom.Camera.Define(stage, f"{root}/Pan/Tilt/Camera")
        camera.AddTranslateOp().Set(Gf.Vec3d(.087, 0, 0))
        camera.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(1, -1, -1), 120).GetQuat()))
        camera.GetFocalLengthAttr().Set(17)
        camera.GetClippingRangeAttr().Set(Gf.Vec2f(.06, 80))
        self.camera_path = str(camera.GetPath())
        self.pan = self.tilt = self.pan_target = self.tilt_target = 0.
        self.pan_op.Set(0.)
        self.tilt_op.Set(0.)

    def command(self, pan, tilt):
        self.pan_target = float(np.clip(pan, -160., 160.))
        self.tilt_target = float(np.clip(tilt, -45., 60.))

    def update(self, dt):
        if self.pan == self.pan_target and self.tilt == self.tilt_target:
            return
        self.pan += float(np.clip(self.pan_target - self.pan, -85. * dt, 85. * dt))
        self.tilt += float(np.clip(self.tilt_target - self.tilt, -65. * dt, 65. * dt))
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.pan_op.Set(self.pan)
            self.tilt_op.Set(-self.tilt)

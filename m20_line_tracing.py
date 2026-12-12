"""Camera-based, low-speed tape following for the simulated M20."""
import math

import numpy as np


def tape_centers(image):
    """Locate the simulated silver stripe, scanning from near to far."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] < 3 or min(image.shape[:2]) < 64:
        return None
    rgb = image[:, :, :3].astype(np.float32)
    if np.issubdtype(image.dtype, np.integer):
        rgb /= 255.
    height, width = rgb.shape[:2]
    gray = rgb.mean(axis=2)
    silver = (gray > .65) & (np.ptp(rgb, axis=2) < .15)
    matches = []
    for fraction in (.97, .91, .85, .79, .73, .67, .61, .55, .49, .43, .37):
        row = round(height * fraction)
        edges = np.flatnonzero(np.diff(np.r_[False, silver[row], False]))
        candidates = []
        for left, right in edges.reshape(-1, 2):
            span = right - left
            if not 2 <= span <= width * .42:
                continue
            candidates.append((left + right - 1) * .5)
        if candidates:
            reference = matches[-1][0] if matches else width * .5
            center = min(candidates, key=lambda value: abs(value - reference))
            if not matches or abs(center - reference) <= width * .26:
                matches.append((center, row))
    if len(matches) < 2:
        return None
    return np.asarray(matches)


def rounded_tape(control_points, footprints):
    """Fit tangent circular fillets and check the footprint all along the tape."""
    from plan_route import HEADING_ANGLES, ORIGIN, SIZE

    controls = np.asarray(control_points, dtype=float)
    closed = len(controls) >= 4 and np.linalg.norm(controls[0] - controls[-1]) < .35
    if closed:
        controls[-1] = controls[0]
    vectors = np.diff(controls, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    if min(lengths) < .5:
        raise ValueError("Tape points must be at least 0.5 m apart.")
    directions = vectors / lengths[:, None]
    incoming = directions if closed else directions[:-1]
    outgoing = np.roll(directions, -1, axis=0) if closed else directions[1:]
    turns = np.arctan2(incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0],
                       np.sum(incoming * outgoing, axis=1))
    for radius in (1., .8, .65):
        trim = radius * np.tan(abs(turns) / 2.)
        before = np.roll(trim, 1) if closed else np.r_[0., trim]
        after = trim if closed else np.r_[trim, 0.]
        if np.any(trim > 10.) or np.any(before + after >= lengths - .08):
            continue
        points, headings = [], []
        start = controls[0] + before[0] * directions[0]
        for i, direction in enumerate(directions):
            heading = math.atan2(direction[1], direction[0])
            end = controls[i+1] - after[i] * direction
            line = np.linspace(start, end, math.ceil(np.linalg.norm(end-start) / .02) + 1)
            points.extend(line)
            headings.extend([heading] * len(line))
            if i < len(turns):
                turn = turns[i]
                if abs(turn) < 1e-5:
                    start = end
                    continue
                normal = math.copysign(1., turn) * np.array([-direction[1], direction[0]])
                center = end + radius * normal
                angles = np.linspace(0., turn, math.ceil(radius * abs(turn) / .02) + 1)[1:]
                normals = np.column_stack((np.cos(angles)*normal[0] - np.sin(angles)*normal[1],
                                           np.sin(angles)*normal[0] + np.cos(angles)*normal[1]))
                arc = center - radius * normals
                points.extend(arc)
                headings.extend(heading + angles)
                start = arc[-1]
        path = np.asarray(points)
        if closed:
            path[-1] = path[0]
        cells = np.floor((path - ORIGIN) / SIZE).astype(int)
        indices = np.argmin(abs(np.angle(np.exp(1j * (np.asarray(headings)[:, None] - HEADING_ANGLES)))), axis=1)
        if np.all((cells >= 0) & (cells < footprints.shape[1:])) and footprints[indices, *cells.T].all():
            distinct = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6]
            return path[distinct]
    raise ValueError("No clear tape route with a turn radius of at least 0.65 m. Move the corner points.")


def lap_checkpoints(path, position, travel_heading):
    """Return four ordered checkpoints, ending back at the starting station."""
    closed = len(path) > 2 and np.linalg.norm(path[0] - path[-1]) < 1e-6
    if not closed:
        raise ValueError("Close the tape loop by clicking near the first point.")
    segments = np.diff(path, axis=0)
    station = np.r_[0., np.cumsum(np.linalg.norm(segments, axis=1))]
    start = int(np.argmin(np.linalg.norm(path[:-1] - position, axis=1)))
    if np.linalg.norm(path[start] - position) > .40:
        raise ValueError("Place M20 on the tape before starting the lap test.")
    forward = np.array([math.cos(travel_heading), math.sin(travel_heading)])
    direction = 1. if segments[start] @ forward >= 0. else -1.
    targets = (station[start] + direction * station[-1] * np.arange(1, 5) / 4.) % station[-1]
    return np.column_stack([np.interp(targets, station, path[:, axis]) for axis in (0, 1)])


def project_onto_tape(point, path):
    starts = path[:-1]
    segments = np.diff(path, axis=0)
    fractions = np.clip(np.sum((point - starts) * segments, axis=1) / np.sum(segments**2, axis=1), 0., 1.)
    candidates = starts + fractions[:, None] * segments
    index = np.argmin(np.sum((candidates - point)**2, axis=1))
    return candidates[index]


class CameraLineTracer:
    def __init__(self, stage):
        from pxr import Gf, UsdGeom

        self.stage = stage
        self.tape_root = "/World/LineTracingTape"
        self.cameras = {}
        for direction, sign in (("front", 1.), ("rear", -1.)):
            path = f"/World/Robot/M20/base_link/{direction.title()}LineCamera"
            camera = UsdGeom.Camera.Define(stage, path)
            eye = Gf.Vec3d(sign * .43, 0., .04)
            look = Gf.Vec3d(sign * 1.45, 0., -.69)
            camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(eye, look, Gf.Vec3d(0, 0, 1)).GetInverse())
            camera.GetFocalLengthAttr().Set(15.)
            camera.GetHorizontalApertureAttr().Set(38.)
            camera.GetVerticalApertureAttr().Set(23.75)
            camera.GetClippingRangeAttr().Set(Gf.Vec2f(.04, 12.))
            self.cameras[direction] = path
        self.stop()

    def start(self, direction, now):
        self.stop()
        self.direction = direction
        self.started_at = now
        self.state = "acquiring"

    def stop(self):
        self.image = None
        self.images = {}
        self.result = None
        self.bend = 0.
        self.source = None
        self.command = (0., 0.)
        self.sample_at = self.last_seen = self.primary_seen = -math.inf
        self.state = "idle"

    def camera_image(self, direction):
        from PIL import Image, ImageDraw
        from pxr import UsdGeom

        # Render the tape geometry through the selected USD camera on the CPU,
        # keeping the Gaussian scene and main RTX viewport independent.
        cache = UsdGeom.XformCache()
        camera = UsdGeom.Camera.Get(self.stage, self.cameras[direction])
        self.camera_world = np.asarray(cache.GetLocalToWorldTransform(camera.GetPrim()))
        view = np.asarray(cache.GetLocalToWorldTransform(camera.GetPrim()).GetInverse())
        width, height = 320, 200
        focal = float(camera.GetFocalLengthAttr().Get())
        scale_x = focal * width / camera.GetHorizontalApertureAttr().Get()
        scale_y = focal * height / camera.GetVerticalApertureAttr().Get()
        self.pixel_scale = np.array([scale_x, -scale_y])
        self.image_center = np.array([width / 2, height / 2])
        image = Image.new("RGB", (width, height), (128, 128, 128))
        pixels = ImageDraw.Draw(image)
        for name, color in (("Edge", (20, 20, 20)), ("Aluminum", (215, 218, 221))):
            mesh = UsdGeom.Mesh.Get(self.stage, f"{self.tape_root}/{name}")
            if not mesh:
                continue
            points = np.asarray(mesh.GetPointsAttr().Get())
            local = points @ view[:3, :3] + view[3, :3]
            depth = -local[:, 2]
            denominator = np.maximum(depth, .04)
            projected = np.column_stack((width/2 + scale_x*local[:, 0]/denominator,
                                         height/2 - scale_y*local[:, 1]/denominator))
            faces = np.arange(0, len(points)-2, 2)[:, None] + [0, 2, 3, 1]
            nearest = depth[faces].min(axis=1)
            for face in projected[faces[(nearest > .04) & (nearest < 8.)]]:
                pixels.polygon([tuple(point) for point in face], fill=color)
        return np.asarray(image)

    def camera_observation(self, direction, pose, floor_height):
        image = self.camera_image(direction)
        self.images[direction] = image
        if direction == self.direction:
            self.image = image
        centers = tape_centers(image)
        if centers is None:
            return np.empty((0, 2))
        rays = np.column_stack(((centers-self.image_center) / self.pixel_scale, -np.ones(len(centers))))
        rays = (rays @ self.camera_world[:3, :3])
        rays = rays[rays[:, 2] < -.10]
        eye = self.camera_world[3, :3]
        points = eye + rays * ((floor_height + .038 - eye[2]) / rays[:, 2])[:, None]
        delta = points[:, :2] - pose[:2]
        heading = pose[2] + (math.pi if self.direction == "rear" else 0.)
        return delta @ [[math.cos(heading), -math.sin(heading)],
                        [math.sin(heading), math.cos(heading)]]

    @staticmethod
    def trailing_correction(observation):
        nearby = observation[(observation[:, 0] < -.25) & (observation[:, 0] > -1.3)]
        if len(nearby) < 2 or np.ptp(nearby[:, 0]) < .10:
            return None
        slope, offset = np.linalg.lstsq(np.column_stack((nearby[:, 0], np.ones(len(nearby)))),
                                        nearby[:, 1], rcond=None)[0]
        if abs(offset) > .40 or abs(slope) > .85:
            return None
        return float(np.clip(1.8 * offset + 1.2 * slope, -1.2, 1.2))

    def step(self, now, speed, pose, floor_height):
        if self.state not in ("acquiring", "tracking"):
            return (0., 0.)
        if now - self.sample_at >= .08:
            self.sample_at = now
            ahead = self.camera_observation(self.direction, pose, floor_height)
            trailing_camera = "rear" if self.direction == "front" else "front"
            trailing = self.trailing_correction(self.camera_observation(trailing_camera, pose, floor_height))
            ahead = ahead[ahead[:, 0] > .25]
            self.result = None
            self.source = None
            if len(ahead):
                curvature = 2. * ahead[:, 1] / np.sum(ahead**2, axis=1)
                self.result = float(curvature[np.argmin(abs(ahead[:, 0] - .58))])
                self.bend = float(np.max(np.abs(curvature)))
                self.primary_seen = now
                self.source = self.direction
                if trailing is not None and self.bend < .45:
                    self.result = .85 * self.result + .15 * trailing
                    self.source = "both"
            elif trailing is not None and now - self.primary_seen <= 1.2:
                self.result = trailing
                self.bend = abs(trailing)
                self.source = trailing_camera
            if self.result is not None:
                self.last_seen = now
        if self.result is None or now - self.last_seen > .35:
            self.command = (0., 0.)
            limit = self.started_at + 2. if self.state == "acquiring" else self.last_seen + .7
            if now > limit:
                self.stop()
                self.state = "lost"
            return self.command
        self.state = "tracking"
        curvature = self.result
        recovering = self.source not in (self.direction, "both")
        speed = min(.10 if recovering else .36, speed, .21 / max(.01, self.bend, abs(curvature)))
        correction = float(np.clip(speed * curvature, -.30, .30))
        self.command = (speed if self.direction == "front" else -speed, correction)
        return self.command


def draw_tape(stage, centers, floor, root="/World/LineTracingTape"):
    """Place a silver tape strip with dark edges on the surveyed surface."""
    from pxr import Gf, UsdGeom, UsdShade

    stage.RemovePrim(root)
    UsdGeom.Xform.Define(stage, root)
    tangents = np.gradient(centers, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    for name, width, height, color in (
        ("Edge", .12, .035, (.012, .012, .012)), ("Aluminum", .075, .038, (.72, .74, .76)),
    ):
        mesh = UsdGeom.Mesh.Define(stage, f"{root}/{name}")
        vertices = [Gf.Vec3f(*point, floor(point[1]) + height)
                    for center, lateral in zip(centers, normals)
                    for point in (center - width / 2 * lateral, center + width / 2 * lateral)]
        mesh.CreatePointsAttr(vertices)
        mesh.CreateFaceVertexCountsAttr([4] * (len(centers) - 1))
        mesh.CreateFaceVertexIndicesAttr([index for i in range(len(centers)-1)
                                         for index in (i*2, i*2+2, i*2+3, i*2+1)])
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        material = UsdShade.Material.Define(stage, f"{root}/{name}Material")
        shader = UsdShade.Shader.Define(stage, f"{root}/{name}Material/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        from pxr import Sdf
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(c * .45 for c in color)))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(.7 if name == "Aluminum" else 0.)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.42)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

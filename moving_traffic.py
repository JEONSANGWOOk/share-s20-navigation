"""Moving pedestrians and AGVs for the S20 simulator."""
from dataclasses import dataclass
import math

import numpy as np
from pxr import Gf, Usd, UsdGeom

from plan_route import ORIGIN, SIZE, floor_height


@dataclass
class Actor:
    kind: str
    start: np.ndarray
    end: np.ndarray
    position: np.ndarray
    radius: float
    speed: float
    heading: float
    transform: object
    legs: tuple
    outbound: bool = True
    stride: float = 0.


class MovingTraffic:
    def __init__(self, stage, floor_profile):
        self.stage = stage
        self.floor_profile = floor_profile
        self.actors = []
        self.running = True
        self.last_update = None

    def add(self, kind, start, end, occupied, floor, robot_position):
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        length = np.linalg.norm(end - start)
        radius, speed = (.23, .70) if kind == "Person" else (.43, .45)
        if length < .75:
            return "Choose two patrol points at least 0.75 m apart."
        if np.linalg.norm(start - robot_position) < radius + .72 or any(
            np.linalg.norm(start - actor.position) < radius + actor.radius + .10 for actor in self.actors
        ):
            return "Choose a start with space around MoMa and other moving obstacles."
        steps = np.linspace(start, end, math.ceil(length / (SIZE / 2)) + 1)
        offsets = np.arange(-math.ceil(radius / SIZE), math.ceil(radius / SIZE) + 1)
        xx, yy = np.meshgrid(offsets, offsets)
        disk = np.column_stack((xx.ravel(), yy.ravel()))
        disk = disk[np.linalg.norm(disk * SIZE, axis=1) <= radius]
        cells = np.floor((steps - ORIGIN) / SIZE).astype(int)[:, None, :] + disk
        if not np.all((cells >= 0) & (cells < occupied.shape)):
            return "Patrol crosses the map boundary."
        i, j = cells[..., 0], cells[..., 1]
        if occupied[i, j].any() or not floor[i, j].all():
            return "Patrol is blocked or lacks floor support. Choose a clear straight aisle."
        heading = math.atan2(*(end - start)[::-1])
        path = f"/World/MovingTraffic/{kind}_{len(self.actors) + 1}"
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            root = UsdGeom.Xform.Define(self.stage, path)
            root.GetPrim().SetDisplayName(f"{kind} {len(self.actors) + 1}")
            transform = root.MakeMatrixXform()
            legs = self.person(path) if kind == "Person" else self.agv(path)
            actor = Actor(kind, start, end, start.copy(), radius, speed, heading, transform, legs)
            self.actors.append(actor)
            self.update_visual(actor)
        return None

    def shape(self, schema, path, scale, position, color):
        shape = schema.Define(self.stage, path)
        shape.AddTranslateOp().Set(Gf.Vec3d(*position))
        shape.AddScaleOp().Set(Gf.Vec3f(*scale))
        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        return shape

    def person(self, path):
        self.shape(UsdGeom.Sphere, path + "/Head", (.105, .105, .13), (0, 0, 1.62), (.8, .56, .40))
        self.shape(UsdGeom.Capsule, path + "/Torso", (.12, .16, .18), (0, 0, 1.21), (.96, .48, .09))
        for side in (-1, 1):
            self.shape(UsdGeom.Capsule, f"{path}/Arm_{side + 1}", (.04, .04, .15),
                       (0, .20 * side, 1.15), (.96, .48, .09))
        legs = []
        for index, y in enumerate((-.105, .105)):
            leg = UsdGeom.Xform.Define(self.stage, f"{path}/Leg_{index}")
            leg.AddTranslateOp().Set(Gf.Vec3d(0., y, .80))
            legs.append(leg.AddRotateYOp())
            self.shape(UsdGeom.Capsule, f"{path}/Leg_{index}/Shin", (.066, .066, .23),
                       (0., 0., -.33), (.13, .20, .31))
        return tuple(legs)

    def agv(self, path):
        self.shape(UsdGeom.Cube, path + "/Chassis", (.32, .25, .13), (0, 0, .18), (.08, .53, .86))
        self.shape(UsdGeom.Cube, path + "/Payload", (.23, .18, .075), (-.04, 0, .38), (.74, .82, .86))
        self.shape(UsdGeom.Cube, path + "/Front", (.025, .22, .03), (.32, 0, .19), (.98, .83, .2))
        for i, (x, y) in enumerate(((-.22, -.22), (-.22, .22), (.22, -.22), (.22, .22))):
            self.shape(UsdGeom.Sphere, f"{path}/Wheel_{i}", (.09, .05, .09), (x, y, .09), (.055, .07, .09))
        return ()

    def update_visual(self, actor):
        x, y = actor.position
        rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(actor.heading))
        actor.transform.Set(Gf.Matrix4d(1.).SetRotate(rotation).SetTranslateOnly(
            Gf.Vec3d(x, y, floor_height(y, self.floor_profile))))
        for index, leg in enumerate(actor.legs):
            leg.Set(float(22 * math.sin(actor.stride + index * math.pi)))

    def step(self, now, robot_position, occupied):
        dt = min(.10, now - self.last_update) if self.last_update is not None else 0.
        self.last_update = now
        if not self.running or not self.actors or dt <= 0.:
            return
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for actor in self.actors:
                target = actor.end if actor.outbound else actor.start
                delta = target - actor.position
                distance = np.linalg.norm(delta)
                if distance < .035:
                    actor.outbound = not actor.outbound
                    continue
                desired = math.atan2(delta[1], delta[0])
                angle_error = math.remainder(desired - actor.heading, 2 * math.pi)
                actor.heading += float(np.clip(angle_error, -2.2 * dt, 2.2 * dt))
                travel = min(actor.speed * dt, distance)
                trial = actor.position + delta / distance * travel
                lo, hi, mask = self.disk(trial, actor.radius, occupied.shape)
                blocked = (occupied[lo[0]:hi[0], lo[1]:hi[1]] & mask).any()
                if (abs(angle_error) < .14 and not blocked
                        and np.linalg.norm(trial - robot_position) >= actor.radius + .68
                        and all(other is actor or np.linalg.norm(trial - other.position) >=
                                actor.radius + other.radius + .08 for other in self.actors)):
                    actor.position = trial
                    actor.stride += travel * 12.
                self.update_visual(actor)

    @staticmethod
    def disk(point, radius, shape):
        lo = np.maximum(0, np.floor((point - radius - ORIGIN) / SIZE).astype(int))
        hi = np.minimum(shape, np.ceil((point + radius - ORIGIN) / SIZE).astype(int))
        x = ORIGIN[0] + (np.arange(lo[0], hi[0]) + .5) * SIZE - point[0]
        y = ORIGIN[1] + (np.arange(lo[1], hi[1]) + .5) * SIZE - point[1]
        return lo, hi, x[:, None] ** 2 + y[None, :] ** 2 <= radius ** 2

    def scan_grid(self, occupied):
        if not self.actors:
            return occupied
        scan = occupied.copy()
        for actor in self.actors:
            lo, hi, disk = self.disk(actor.position, actor.radius, occupied.shape)
            scan[lo[0]:hi[0], lo[1]:hi[1]] |= disk
        return scan

    def allows_robot_step(self, current, trial):
        return all(np.linalg.norm(trial - actor.position) >= actor.radius + .64
                   or np.linalg.norm(trial - actor.position) > np.linalg.norm(current - actor.position)
                   for actor in self.actors)

    def clear(self):
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.stage.RemovePrim("/World/MovingTraffic")
        self.actors.clear()

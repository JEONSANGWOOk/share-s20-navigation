"""Mesh ray casting for the M20 front and rear hemispherical LiDARs."""

import numpy as np
import warp as wp
from pxr import Usd, UsdGeom


MAX_RANGE_M = 60.
MIN_RANGE_M = .10
MOUNTS = {"front": (.32028, 0., -.013), "rear": (-.32028, 0., -.013)}


@wp.kernel
def cast_scene(mesh: wp.uint64, origin: wp.vec3, directions: wp.array(dtype=wp.vec3),
               maximum: float, distances: wp.array(dtype=float)):
    ray = wp.tid()
    query = wp.mesh_query_ray(mesh, origin, directions[ray], maximum)
    distances[ray] = query.t if query.result else maximum


def scan_directions():
    azimuth, elevation = np.meshgrid(np.linspace(0., 2 * np.pi, 144, endpoint=False),
                                     np.deg2rad(np.linspace(0., 90., 24)))
    ring = np.cos(elevation)
    return np.column_stack((ring.ravel() * np.cos(azimuth).ravel(),
                            ring.ravel() * np.sin(azimuth).ravel(), np.sin(elevation).ravel()))


def mesh_arrays(root):
    points, faces = [], []
    offset = 0
    cache = UsdGeom.XformCache()
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get())
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        world = np.asarray(cache.GetLocalToWorldTransform(prim))
        points.append(vertices @ world[:3, :3] + world[3, :3])
        if np.all(counts == 3):
            faces.append(indices + offset)
        else:
            starts = np.r_[0, np.cumsum(counts[:-1])]
            faces.append(np.asarray([
                (indices[start], indices[start + edge], indices[start + edge + 1])
                for start, count in zip(starts, counts) for edge in range(1, count - 1)
            ]).ravel() + offset)
        offset += len(vertices)
    if not points or not any(len(part) for part in faces):
        raise ValueError("The S20 scan has no LiDAR collision triangles.")
    return np.concatenate(points).astype(np.float32), np.concatenate(faces).astype(np.int32)


def box_distance(origin, directions, box):
    inverse = 1. / np.where(np.abs(directions) < 1.e-9, 1.e-9, directions)
    a, b = (np.asarray(box)[:, None, :] - origin) * inverse
    entry = np.minimum(a, b).max(axis=1)
    exit = np.maximum(a, b).min(axis=1)
    return np.where((entry > 0.) & (exit >= entry), entry, np.inf)


class M20Lidar:
    def __init__(self, points, indices, device=None):
        self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        self.mesh = wp.Mesh(points=wp.array(points, dtype=wp.vec3, device=self.device),
                            indices=wp.array(indices, dtype=wp.int32, device=self.device))
        self.rays = scan_directions()
        self.distances = wp.empty(len(self.rays), dtype=float, device=self.device)

    def scan(self, body_position, body_rotation, boxes=(), removed=()):
        scans = {}
        for name, offset in MOUNTS.items():
            sign = 1. if name == "front" else -1.
            # The Airy dome axis faces away from the corresponding end of the chassis.
            sensor_to_body = np.array([[0., 0., sign], [0., 1., 0.], [-sign, 0., 0.]])
            rotation = body_rotation @ sensor_to_body
            origin = body_position + body_rotation @ offset
            directions = self.rays @ rotation.T
            rays = wp.array(directions.astype(np.float32), dtype=wp.vec3, device=self.device)
            wp.launch(cast_scene, dim=len(directions),
                      inputs=[self.mesh.id, wp.vec3(*origin), rays, MAX_RANGE_M, self.distances], device=self.device)
            distances = self.distances.numpy()
            for box in boxes:
                distances = np.minimum(distances, box_distance(origin, directions, box))
            detected = (distances >= MIN_RANGE_M) & (distances < MAX_RANGE_M)
            hits = origin + directions[detected] * distances[detected, None]
            for x0, y0, x1, y1 in removed:
                hits = hits[~((hits[:, 0] >= x0) & (hits[:, 0] <= x1) &
                              (hits[:, 1] >= y0) & (hits[:, 1] <= y1))]
            scans[name] = (origin, rotation, hits.astype(np.float32))
        return scans

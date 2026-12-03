import numpy as np

from plan_route import ORIGIN, SIZE


ANGLE_MIN = -np.pi
ANGLE_STEP = 2 * np.pi / 240


def scan_lidar_ranges(occupied, pose, max_range=7.0):
    """Cast a planar scan against the mesh-derived obstacle grid."""
    angles = pose[2] + ANGLE_MIN + np.arange(240) * ANGLE_STEP
    distances = np.arange(SIZE / 2, max_range, SIZE / 2)
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    samples = np.asarray(pose[:2]) + directions[:, None, :] * distances[None, :, None]
    cells = np.floor((samples - ORIGIN) / SIZE).astype(int)
    valid = np.all((cells >= 0) & (cells < occupied.shape), axis=-1)
    x, y = np.moveaxis(np.clip(cells, 0, np.asarray(occupied.shape) - 1), -1, 0)
    hits = valid & occupied[x, y]
    found = np.any(hits, axis=1)
    first = np.argmax(hits, axis=1)
    endpoints = samples[np.arange(len(angles))[found], first[found]]
    return np.where(found, distances[first], 0.), endpoints


def scan_lidar(occupied, pose, max_range=7.0):
    return scan_lidar_ranges(occupied, pose, max_range)[1]

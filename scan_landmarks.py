"""Find red extinguisher and open doorway candidates in a surveyed scan."""

import math

import numpy as np

from plan_route import HEADING_ANGLES, ORIGIN, SIZE, clear_straight_segment, floor_height


def extinguisher_candidates(positions, colors, opacities, floor_profile):
    red, green, blue = colors.T
    mask = ((red > .38) & (red > 1.65 * green) & (red > 1.60 * blue)
            & (red - green > .18) & (opacities > .25))
    points = positions[mask]
    height = points[:, 2] - floor_height(points[:, 1], floor_profile)
    points = points[(height > .12) & (height < .95)].copy()
    points[:, 2] -= floor_height(points[:, 1], floor_profile)
    cells = {}
    for index, cell in enumerate(np.floor(points[:, :2] / .12).astype(int)):
        cells.setdefault(tuple(cell), []).append(index)
    candidates = []
    while cells:
        cell, indices = cells.popitem()
        neighbors = [cell]
        for x, y in neighbors:
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    key = (x + dx, y + dy)
                    if key in cells:
                        indices.extend(cells.pop(key))
                        neighbors.append(key)
        if len(indices) < 30:
            continue
        cluster = points[indices]
        horizontal = cluster[:, :2] - np.median(cluster[:, :2], axis=0)
        _, axes = np.linalg.eigh(horizontal.T @ horizontal)
        across = horizontal @ axes[:, -1]
        # Adjacent extinguishers can share a red base. Look for two distinct bodies above it.
        body = cluster[:, 2] > .26
        split = None
        if np.count_nonzero(body) >= 60:
            lo, hi = np.percentile(across[body], [5, 95])
            if .29 <= hi - lo <= .70:
                bins = np.arange(lo - .015, hi + .045, .035)
                counts, edges = np.histogram(across[body], bins)
                valley = [i for i in range(3, len(counts) - 3)
                          if counts[i] < .45 * min(counts[:i].max(), counts[i + 1:].max())]
                if valley:
                    index = min(valley, key=lambda i: counts[i])
                    split = (edges[index] + edges[index + 1]) / 2
        if split is not None:
            pair = [extinguisher_body(cluster[side]) for side in (across < split, across >= split)]
            if all(point is not None for point in pair):
                candidates.extend(pair)
                continue
        point = extinguisher_body(cluster)
        if point is not None:
            candidates.append(point)
    return candidates


def extinguisher_body(cluster):
    if len(cluster) < 30:
        return None
    low, high = np.percentile(cluster, [5, 95], axis=0)
    height = high[2] - low[2]
    center = np.median(cluster[:, :2], axis=0)
    xy = cluster[:, :2] - center
    _, axes = np.linalg.eigh(xy.T @ xy)
    thickness, width = np.diff(np.percentile(xy @ axes, [5, 95], axis=0), axis=0)[0]
    layers = np.histogram(cluster[:, 2], np.arange(.12, 1.00, .07))[0]
    if (.055 <= thickness <= .30 and .10 <= width <= .34
            and .19 <= height <= .65 and low[2] <= .43 and high[2] >= .34
            and np.count_nonzero(layers >= 4) >= 4):
        return center
    return None


def open_doorways(positions, opacities, floor_profile, occupied, footprints):
    height = positions[:, 2] - floor_height(positions[:, 1], floor_profile)
    header = positions[(height >= 1.82) & (height <= 2.45) & (opacities > .3), :2]
    cells = np.floor((header - ORIGIN) / SIZE).astype(int)
    cells = cells[np.all((cells >= 0) & (cells < occupied.shape), axis=1)]
    upper = np.zeros(occupied.shape, dtype=bool)
    upper[tuple(cells.T)] = True
    matches = []
    for axis, (walls, lintels) in enumerate(((occupied, upper), (occupied.T, upper.T))):
        for row in range(2, walls.shape[0] - 2):
            lower = walls[row - 1:row + 2].any(axis=0)
            overhead = lintels[row - 2:row + 3].any(axis=0)
            edges = np.flatnonzero(lower)
            for left, right in zip(edges[:-1], edges[1:]):
                if not 11 <= right - left <= 23:
                    continue
                support = overhead[left + 1:right].mean()
                if support < .55:
                    continue
                center = (left + right) / 2
                cell = (row, center) if axis == 0 else (center, row)
                point = ORIGIN + (np.asarray(cell) + .5) * SIZE
                normal = np.eye(2)[axis]
                if clear_straight_segment(point - .55 * normal, point + .55 * normal,
                                          footprints, lateral_margin=0.) is not None:
                    matches.append((support - .02 * abs(right - left - 15), point, normal))
    selected = []
    for _, point, normal in sorted(matches, key=lambda item: item[0], reverse=True):
        if not any(np.linalg.norm(point - other) < .65 for other, _ in selected):
            selected.append((point, normal))
    return selected


def approach_pose(target, normal, previous, footprints, components, occupied, half_extents):
    """Return a clear pose facing the landmark on the reachable side of the map."""
    previous = np.asarray(previous)
    previous_cell = np.floor((previous - ORIGIN) / SIZE).astype(int)
    component = (components[tuple(previous_cell)]
                 if np.all((previous_cell >= 0) & (previous_cell < components.shape)) else 0)
    if not component:
        return None
    if normal is None:
        angles = np.linspace(-math.pi, math.pi, 24, endpoint=False)
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
    else:
        directions = (normal, -normal)
    best = None
    half_length, half_width = half_extents
    occupied_cells = np.argwhere(occupied)
    obstacle_xy = ORIGIN + (occupied_cells + .5) * SIZE
    obstacle_xy = obstacle_xy[np.linalg.norm(obstacle_xy - target, axis=1) < 2.7]
    for direction in directions:
        for distance in (.90, 1.05, 1.20, 1.35, 1.50):
            xy = target + distance * direction
            heading = math.atan2(-direction[1], -direction[0])
            cell = np.floor((xy - ORIGIN) / SIZE).astype(int)
            if not np.all((cell >= 0) & (cell < components.shape)):
                continue
            bin_index = int(np.argmin(abs(np.angle(np.exp(1j * (HEADING_ANGLES - heading))))))
            if components[tuple(cell)] != component or not footprints[bin_index, *cell]:
                continue
            ray = np.linspace(xy, target + .27 * direction, 16)
            ray_cells = np.floor((ray - ORIGIN) / SIZE).astype(int)
            if (not np.all((ray_cells >= 0) & (ray_cells < occupied.shape))
                    or occupied[tuple(ray_cells.T)].any()):
                continue
            relative = obstacle_xy - xy
            forward = relative @ -direction
            lateral = np.abs(relative @ [-direction[1], direction[0]])
            side = lateral[abs(forward) <= half_length].min(initial=math.inf) - half_width
            rear = -forward[(forward < 0.) & (lateral <= half_width)].max(initial=-math.inf) - half_length
            score = (np.linalg.norm(xy - previous) + distance * .5
                     + 9. * max(0., .38 - min(side, rear)))
            if best is None or score < best[0]:
                best = score, xy, heading
    return None if best is None else (best[1], best[2])

"""Plan a route on an occupancy grid derived from the SHARE mesh."""
import heapq
import json
from math import atan2, ceil, cos, gcd, hypot, pi, sin
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
PROJECT = Path.home() / "Documents/SHARE/share-pointclouds-studio/Project_2026-12-01_13-48-47"
FLOOR = -0.23
SIZE = 0.06
ORIGIN = np.array([-23.0, -40.0])
SHAPE = (750, 1160)
HEADINGS = 16


def heading_moves():
    moves = []
    for index in range(HEADINGS):
        dx, dy = round(2 * cos(index * pi / 8)), round(2 * sin(index * pi / 8))
        divisor = gcd(dx, dy)
        moves.append((dx // divisor, dy // divisor))
    return moves


MOVES = heading_moves()
HEADING_ANGLES = np.mod(np.arctan2(*np.asarray(MOVES).T[::-1]), 2 * np.pi)


def vertices(path):
    with path.open("rb") as stream:
        for line in stream:
            if line.startswith(b"element vertex "):
                count = int(line.split()[-1])
            if line.rstrip() == b"end_header":
                break
        return np.fromfile(stream, dtype="<f4", count=3 * count).reshape(-1, 3)


def raster(points):
    cells = np.floor((points[:, :2] - ORIGIN) / SIZE).astype(int)
    cells = cells[np.all((cells >= 0) & (cells < SHAPE), axis=1)]
    grid = np.zeros(SHAPE, dtype=bool)
    grid[tuple(cells.T)] = True
    return grid


def occupancy(mesh, clearance, robot_height):
    from scipy.ndimage import distance_transform_edt
    height = mesh[:, 2] - FLOOR
    floor = raster(mesh[abs(height) < 0.065])
    obstacles = raster(mesh[(height > 0.10) & (height < robot_height + .05)])
    return (
        (distance_transform_edt(~floor) * SIZE < 0.17)
        & (distance_transform_edt(~obstacles) * SIZE >= clearance)
    )


def oriented_maps(mesh, dimensions, padding=.033):
    from scipy.ndimage import distance_transform_edt
    height = mesh[:, 2] - floor_height(mesh[:, 1], estimate_floor_profile(mesh))
    support = distance_transform_edt(~raster(mesh[abs(height) < .065])) * SIZE < .17
    occupied = raster(mesh[(height > .10) & (height < dimensions["max"][2] + .05)])
    return footprint_maps(support, occupied, dimensions, padding), occupied, support


def footprint_maps(support, occupied, dimensions, padding=.033):
    try:
        from scipy.ndimage import binary_dilation
    except ModuleNotFoundError:
        def binary_dilation(occupied, structure, border_value):
            dx, dy = np.array(structure.shape) // 2
            rows, columns = occupied.shape
            padded = np.pad(occupied, ((dx, dx), (dy, dy)), constant_values=border_value)
            result = np.zeros_like(occupied)
            for i, j in np.argwhere(structure):
                result |= padded[i:i+rows, j:j+columns]
            return result

    half = np.maximum(-np.array(dimensions["min"][:2]), dimensions["max"][:2]) + padding
    radius = int(np.ceil(np.linalg.norm(half) / SIZE))
    x, y = np.mgrid[-radius:radius+1, -radius:radius+1] * SIZE
    maps = []
    for angle in HEADING_ANGLES:
        c, s = np.cos(angle), np.sin(angle)
        footprint = (abs(c*x + s*y) <= half[0]) & (abs(-s*x + c*y) <= half[1])
        maps.append(support & ~binary_dilation(occupied, structure=footprint, border_value=1))
    return np.asarray(maps)


def obstacle_edit_masks(shape, removed_regions, added_obstacles):
    """Rasterize world-space edits on the surveyed grid."""
    x = (ORIGIN[0] + (np.arange(shape[0]) + .5) * SIZE)[:, None]
    y = (ORIGIN[1] + (np.arange(shape[1]) + .5) * SIZE)[None, :]
    removed = np.zeros(shape, dtype=bool)
    added = np.zeros(shape, dtype=bool)
    for x0, y0, x1, y1 in removed_regions:
        removed |= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    for cx, cy in added_obstacles:
        added |= (abs(x - cx) <= .2) & (abs(y - cy) <= .2)
    return removed, added


def door_lane(entry, exit, narrow, adjust=True):
    """Find a straight surveyed lane with space to align before the doorway."""
    entry, exit = np.asarray(entry), np.asarray(exit)
    delta = exit - entry
    length = np.linalg.norm(delta)
    if not .60 <= length <= 4. + 1e-9:
        return None
    forward = delta / length
    lateral = np.array([-forward[1], forward[0]])
    heading = np.arctan2(forward[1], forward[0])
    index = int(np.argmin(abs(np.angle(np.exp(1j * (HEADING_ANGLES - heading))))))
    approach_headings = (index + np.arange(-2, 3)) % HEADINGS
    retreats = np.arange(.50, min(1.24, 4. - length) + 1e-9, SIZE)
    if adjust:
        retreats = np.r_[retreats, .32, .16, 0.]
    else:
        retreats = [0.]
    fallback = None
    for retreat in retreats:
        if length + retreat > 4. + 1e-9:
            continue
        start = entry - retreat * forward
        line = np.linspace(start, exit, int(np.ceil((length + retreat) / (SIZE / 3))) + 1)
        for shift in ((0., .02, -.02, .04, -.04, .08, -.08, .12, -.12, .16, -.16, .20, -.20, .24, -.24)
                      if adjust else (0.,)):
            offset = lateral * shift
            cells = np.floor((line + offset - ORIGIN) / SIZE).astype(int)
            if not np.all((cells >= 0) & (cells < narrow.shape[1:])):
                continue
            staging = start + offset + np.linspace(-.12, .05, 5)[:, None] * forward
            staging_cells = np.floor((staging - ORIGIN) / SIZE).astype(int)
            if not np.all((staging_cells >= 0) & (staging_cells < narrow.shape[1:])):
                continue
            if (narrow[index, *cells.T].all()
                    and narrow[approach_headings, *cells[0]].all()
                    and narrow[index, *staging_cells.T].all()):
                lane = (start + offset, exit + offset)
                if not adjust:
                    return lane
                if fallback is None:
                    fallback = lane
                edges = line[None, :, :] + offset + np.array([-.04, .04])[:, None, None] * lateral
                edge_cells = np.floor((edges.reshape(-1, 2) - ORIGIN) / SIZE).astype(int)
                if (np.all((edge_cells >= 0) & (edge_cells < narrow.shape[1:]))
                        and narrow[index, *edge_cells.T].all()):
                    return lane
    return fallback


def door_approach_point(previous, entry, exit, narrow):
    forward = np.asarray(exit) - entry
    forward /= np.linalg.norm(forward)
    lateral = np.array([-forward[1], forward[0]])
    side = np.dot(np.asarray(previous) - entry, lateral)
    if abs(side) < .65:
        return None
    for retreat, offset in ((.60, .06), (.60, .15), (.42, .22), (.55, .24), (.34, .19), (0., .95)):
        point = np.asarray(entry) - forward * retreat + np.sign(side) * lateral * offset
        delta = np.asarray(entry) - point
        heading = np.arctan2(delta[1], delta[0])
        index = int(np.argmin(abs(np.angle(np.exp(1j * (HEADING_ANGLES - heading))))))
        line = np.linspace(point, entry, int(np.ceil(np.linalg.norm(delta) / (SIZE / 3))) + 1)
        cells = np.floor((line - ORIGIN) / SIZE).astype(int)
        if np.all((cells >= 0) & (cells < narrow.shape[1:])) and narrow[index, *cells.T].all():
            return [*point.tolist(), float(heading), True, "door_approach"]
    return None


def clear_straight_segment(start, goal, oriented, *, minimum_length=.30, lateral_margin=.03):
    """Check the surveyed robot footprint along a waypoint-to-waypoint line."""
    start, goal = np.asarray(start), np.asarray(goal)
    delta = goal - start
    length = np.linalg.norm(delta)
    if length < minimum_length:
        return None
    heading = atan2(delta[1], delta[0])
    index = int(np.argmin(abs(np.angle(np.exp(1j * (HEADING_ANGLES - heading))))))
    normal = np.array([-sin(heading), cos(heading)])
    line = np.linspace(start, goal, ceil(length / (SIZE / 3)) + 1)
    steps = ceil(lateral_margin / SIZE)
    offsets = np.linspace(-lateral_margin, lateral_margin, 2 * steps + 1)
    samples = line[None, :, :] + offsets[:, None, None] * normal
    cells = np.floor((samples.reshape(-1, 2) - ORIGIN) / SIZE).astype(int)
    if np.all((cells >= 0) & (cells < oriented.shape[1:])) and oriented[index, *cells.T].all():
        return heading
    return None


def straighten_route(points, oriented, *, lateral_margin=.03, preserve_corners=False):
    """Replace runs of a planned route with footprint-checked straight segments."""
    reduced = [points[0]]
    remaining = [(0, len(points) - 1)]
    while remaining:
        start, end = remaining.pop()
        a, b = points[start], points[end]
        if end - start <= 1:
            reduced.append(b)
            continue
        chord = b - a
        relative = points[start + 1:end] - a
        distance = abs(relative[:, 0] * chord[1] - relative[:, 1] * chord[0])
        length = np.linalg.norm(chord)
        nearly_straight = length > .025 and distance.max() <= .12 * length
        # A small correction inside an existing aisle need not pass the wider corner-cut test.
        margin = .03 if nearly_straight else lateral_margin
        if (nearly_straight or not preserve_corners) and clear_straight_segment(
            a, b, oriented, minimum_length=.025, lateral_margin=margin,
        ) is not None:
            reduced.append(b)
            continue
        split = start + 1 + int(np.argmax(distance)) if np.any(distance) else (start + end) // 2
        remaining.extend(((split, end), (start, split)))
    return np.asarray(reduced)


def rounded_waypoint(start, corner, following, oriented, tolerance, *, lateral_margin=0.):
    """Sample a straight approach and a tangent circular arc through a clear corner."""
    start, corner, following = np.asarray(start), np.asarray(corner), np.asarray(following)
    first, second = corner - start, following - corner
    lengths = np.linalg.norm([first, second], axis=1)
    if min(lengths) < .55:
        return None
    incoming, outgoing = first / lengths[0], second / lengths[1]
    turn = atan2(incoming[0] * outgoing[1] - incoming[1] * outgoing[0], incoming @ outgoing)
    if not np.deg2rad(18.) <= abs(turn) <= np.deg2rad(110.):
        return None
    half = abs(turn) / 2
    radius = min(.55, .8 * tolerance / (1. / cos(half) - 1.))
    setback = radius * np.tan(half)
    if radius < .25 or setback > min(lengths) - .25:
        return None
    tangent = corner - setback * incoming
    bearing = atan2(*incoming[::-1])
    normal = np.array([-incoming[1], incoming[0]]) * np.sign(turn)
    center = tangent + radius * normal
    angles = np.linspace(0., turn, ceil(radius * abs(turn) / (SIZE / 3)) + 1)
    arc = center - radius * np.column_stack((np.cos(angles) * normal[0] - np.sin(angles) * normal[1],
                                            np.sin(angles) * normal[0] + np.cos(angles) * normal[1]))
    line = np.linspace(start, tangent, ceil(np.linalg.norm(tangent - start) / (SIZE / 3)) + 1)
    tail = arc[-1] + np.linspace(.04, .20, 5)[:, None] * outgoing
    points = np.vstack((line[:-1], arc, tail))
    headings = np.r_[np.full(len(line) - 1, bearing), bearing + angles, np.full(len(tail), bearing + turn)]
    normals = np.column_stack((-np.sin(headings), np.cos(headings)))
    steps = ceil(lateral_margin / SIZE)
    offsets = np.linspace(-lateral_margin, lateral_margin, 2 * steps + 1)
    samples = points + offsets[:, None, None] * normals
    cells = np.floor((samples - ORIGIN) / SIZE).astype(int)
    bins = np.argmin(abs(np.angle(np.exp(1j * (headings[:, None] - HEADING_ANGLES)))), axis=1)
    if np.all((cells >= 0) & (cells < oriented.shape[1:])) and oriented[bins, cells[..., 0], cells[..., 1]].all():
        return points, headings
    return None


def estimate_floor_profile(mesh):
    """Estimate the surveyed ground level along the building's long axis."""
    from scipy.ndimage import gaussian_filter1d, median_filter

    bands = np.arange(ORIGIN[1], ORIGIN[1] + SHAPE[1] * SIZE + 2., 2.)
    heights = np.arange(-.68, -.10, .025)
    low = mesh[(mesh[:, 2] >= heights[0]) & (mesh[:, 2] < heights[-1])]
    counts, _, _ = np.histogram2d(low[:, 1], low[:, 2], bins=(bands, heights))
    valid = counts.max(axis=1) >= 35
    centers = (bands[:-1] + bands[1:]) / 2
    peaks = (heights[:-1] + heights[1:]) / 2
    levels = np.interp(centers, centers[valid], peaks[np.argmax(counts[valid], axis=1)])
    return np.column_stack((centers, gaussian_filter1d(median_filter(levels, size=3), .85)))


def floor_height(y, profile):
    return np.interp(y, profile[:, 0], profile[:, 1])


def oriented_path(maps, start, goal, heading=None):
    first = range(HEADINGS) if heading is None else [heading]
    states = [(start[0], start[1], h) for h in first if maps[h, *start]]
    queue = [(hypot(x-goal[0], y-goal[1]), 0., (x, y, h)) for x, y, h in states]
    heapq.heapify(queue)
    costs = dict.fromkeys(states, 0.)
    parents = {}
    while queue:
        _, cost, state = heapq.heappop(queue)
        if cost != costs[state]:
            continue
        x, y, h = state
        if (x, y) == goal:
            result = [state]
            while result[-1] in parents:
                result.append(parents[result[-1]])
            return result[::-1]
        neighbors = [(x, y, (h-1)%HEADINGS, 1.25), (x, y, (h+1)%HEADINGS, 1.25)]
        for dx, dy in (MOVES[h], MOVES[(h+8)%HEADINGS]):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < maps.shape[1] and 0 <= ny < maps.shape[2]):
                continue
            patch = maps[h, min(x, nx):max(x, nx)+1, min(y, ny):max(y, ny)+1]
            if patch.all():
                neighbors.append((nx, ny, h, hypot(dx, dy)))
        for nx, ny, nh, weight in neighbors:
            nxt = nx, ny, nh
            new_cost = cost + weight
            if maps[nh, nx, ny] and new_cost < costs.get(nxt, float("inf")):
                costs[nxt] = new_cost
                parents[nxt] = state
                heapq.heappush(queue, (new_cost+hypot(nx-goal[0], ny-goal[1]), new_cost, nxt))
    raise RuntimeError("No driveable robot orientation connects these points")


def nearest(cells, point):
    xy = ORIGIN + (cells + 0.5) * SIZE
    return tuple(cells[np.argmin(np.sum((xy - point) ** 2, axis=1))])


def astar(grid, start, finish):
    def heuristic(node):
        return np.linalg.norm(np.subtract(node, finish))
    queue = [(heuristic(start), 0.0, start)]
    cost = {start: 0.0}
    parent = {}
    steps = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    while queue:
        _, current_cost, current = heapq.heappop(queue)
        if current_cost != cost[current]:
            continue
        if current == finish:
            route = [finish]
            while route[-1] != start:
                route.append(parent[route[-1]])
            return route[::-1]
        x, y = current
        for dx, dy in steps:
            nxt = x + dx, y + dy
            if not (0 <= nxt[0] < grid.shape[0] and 0 <= nxt[1] < grid.shape[1]):
                continue
            if not (grid[nxt] and grid[x + dx, y] and grid[x, y + dy]):
                continue
            new_cost = current_cost + (2**0.5 if dx and dy else 1)
            if new_cost < cost.get(nxt, float("inf")):
                parent[nxt] = current
                cost[nxt] = new_cost
                heapq.heappush(queue, (new_cost + heuristic(nxt), new_cost, nxt))
    raise RuntimeError("Endpoints have no connected route")


def main():
    from scipy.ndimage import label
    from PIL import Image

    mesh = vertices(next(PROJECT.glob("*_mesh01/ply/Model.ply")))
    profile = estimate_floor_profile(mesh)
    np.save(ROOT / "floor_profile.npy", profile)
    dimensions = json.loads((ROOT / "moma_dimensions.json").read_text())
    oriented, occupied, floor_support = oriented_maps(mesh, dimensions)
    grid = np.any(oriented, axis=0)
    np.save(ROOT / "oriented.npy", oriented)
    narrow, _, _ = oriented_maps(mesh, dimensions, padding=.012)
    np.save(ROOT / "oriented_narrow.npy", narrow)
    np.save(ROOT / "lidar_obstacles.npy", occupied)
    np.save(ROOT / "drivable.npy", grid)
    walkable = grid.T[::-1]
    image = np.empty((*walkable.shape, 3), dtype=np.uint8)
    image[:] = (28, 34, 45)
    from scipy.ndimage import binary_closing, binary_dilation
    # Close small holes between sampled mesh vertices while preserving door widths.
    nav_obstacles = occupied | binary_closing(occupied, iterations=2)
    np.save(ROOT / "nav_static_obstacles.npy", nav_obstacles)
    np.save(ROOT / "nav_floor_support.npy", floor_support)
    all_geometry = binary_dilation(raster(mesh), iterations=1)
    ground_obstacles = raster(mesh[(mesh[:, 2] > FLOOR + .10) & (mesh[:, 2] < FLOOR + 1.45)])
    image[all_geometry.T[::-1]] = (65, 75, 90)
    image[ground_obstacles.T[::-1]] = (120, 133, 149)
    Image.fromarray(image).resize((330, 510), Image.Resampling.NEAREST).save(ROOT / "drivable.png")
    components, _ = label(grid)
    np.save(ROOT / "drivable_components.npy", components)
    counts = np.bincount(components.ravel())
    valid = (components > 0) & (counts[components] > 450)
    cells = np.argwhere(valid)
    start = nearest(cells, np.array([4.3, -1.4]))
    connected = np.argwhere(components == components[start])
    finish = nearest(connected, np.array([-.11, .53]))
    route = oriented_path(oriented, start, finish)
    points = ORIGIN + (np.array(route)[:, :2] + 0.5) * SIZE
    points = points[np.r_[True, np.any(np.diff(points, axis=0), axis=1)]]
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    if length < 1.0:
        raise RuntimeError("Could not select a useful route on the connected floor")
    result = dict(floor=FLOOR, clearance=dimensions["clearance"], points=points.tolist(), distance=float(length))
    (ROOT / "route.json").write_text(json.dumps(result, indent=2))
    print(f"Route {points[0]} to {points[-1]}: {length:.2f} m, {len(points)} cells")


if __name__ == "__main__":
    main()

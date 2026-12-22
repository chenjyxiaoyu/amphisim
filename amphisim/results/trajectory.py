"""Summarize committed trajectories on time and first-arrival spatial axes."""

import numpy as np


def trajectory_statistics(time, paths, start, end):
    paths = np.asarray(paths, dtype=float)
    indices = np.linspace(0, len(time) - 1, min(501, len(time)), dtype=int)
    bands = np.quantile(paths, [.05, .95], axis=0)[:, indices]
    result = {"time_s": time[indices], "position_quantiles_m": bands}
    delta = np.asarray(end) - start
    length = np.linalg.norm(delta)
    if len(paths) < 2 or length <= 1e-12:
        return result
    axis = delta / length
    u = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    u /= np.linalg.norm(u)
    basis = np.array([u, np.cross(axis, u)])
    along = (paths - start) @ axis
    reach = np.sort(along.max(axis=1))[-int(np.ceil(.9 * len(paths)))]
    if reach <= 1e-12:
        return result
    distances = np.linspace(0, reach, 101)
    angles = np.linspace(0, 2 * np.pi, 49)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    rings = np.full((len(distances), len(circle), 3), np.nan)
    arrived = np.zeros((len(distances), len(paths)), dtype=bool)
    for i, distance in enumerate(distances):
        points = []
        for j, (path, progress) in enumerate(zip(paths, along, strict=True)):
            hits = np.flatnonzero((progress[:-1] <= distance) & (progress[1:] >= distance))
            if progress[0] == distance:
                point = path[0]
            elif len(hits):
                k = hits[0]
                step = progress[k + 1] - progress[k]
                point = path[k] if step == 0 else path[k] + (distance - progress[k]) / step * (path[k+1] - path[k])
            else:
                continue
            points.append(point)
            arrived[i, j] = True
        if len(points) < 2:
            continue
        centerline = start + distance * axis
        cross = (points - centerline) @ basis.T
        center = np.median(cross, axis=0)
        deviations = cross - center
        _, singular, directions = np.linalg.svd(deviations, full_matrices=False)
        adapted = deviations @ directions.T
        normalized = np.divide(adapted, singular, out=np.zeros_like(adapted), where=singular > 1e-12)
        radii = np.sort(np.linalg.norm(normalized, axis=1))
        radius = radii[int(np.ceil(.9 * len(radii))) - 1]
        rings[i] = centerline + (center + (circle * singular * radius) @ directions) @ basis
    result.update(sections_m=distances, rings_world_m=rings, arrival_count=arrived.sum(axis=1),
                  arrival_mask=arrived)
    return result

"""Display mesh in the recorded body frame, swept disk limits and water shadows."""

import numpy as np
from scipy.spatial.transform import Rotation

AIR = "#ff831c"
WATER = "#006ccc"


def plane(axis):
    unit = axis / np.linalg.norm(axis)
    tangent = np.cross(unit, np.eye(3)[np.argmin(abs(unit))])
    tangent /= np.linalg.norm(tangent)
    return np.array([tangent, np.cross(unit, tangent)])


def shell(start, end, widths, sides=10):
    """Closed elliptical section between two mount points."""
    angle = np.arange(sides) * (2 * np.pi / sides)
    offset = (np.column_stack((np.cos(angle), np.sin(angle))) * widths) @ plane(end - start)
    lower, upper = start + offset, end + offset
    walls = np.stack((lower, np.roll(lower, -1, axis=0), np.roll(upper, -1, axis=0), upper), axis=1)
    return [lower[::-1], upper, *walls]


class Airframe:
    def __init__(self, arms, axes, radius):
        self.arms = arms
        self.axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
        self.planes = np.array([plane(axis) for axis in self.axes])
        self.radius = radius
        self.faces = []
        self.colors = []

        def add(faces, color):
            self.faces.extend(faces)
            self.colors.extend([color] * len(faces))

        scale = np.linalg.norm(arms[:, :2], axis=1).mean()
        vertical = np.array([0., 0., scale])
        add(shell(-.17 * vertical, .10 * vertical, (.31 * scale, .48 * scale), 16), "#334458")
        add(shell(.10 * vertical, .17 * vertical, (.27 * scale, .44 * scale), 16), "#edf4fa")
        nose = np.array([.32 * scale, 0., 0.])
        add(shell(nose + .17 * vertical, nose + .18 * vertical, (.12 * scale, .055 * scale)), "#e84d42")
        for arm, axis in zip(arms, self.axes, strict=True):
            base = arm - .36 * radius * axis
            add(shell(np.zeros(3), base, .105 * radius, 6), "#526477")
            add(shell(base - .04 * radius * axis, arm - .04 * radius * axis, .18 * radius), "#202f40")
            add(shell(arm - .13 * radius * axis, arm - .08 * radius * axis, .19 * radius), "#b5c7d4")
        self.vertices, self.indices = np.unique(np.concatenate(self.faces), axis=0, return_inverse=True)
        self.splits = np.cumsum(list(map(len, self.faces)))[:-1]

    def bounds(self, history):
        rotations = Rotation.from_quat(history["quaternion_wxyz"][:, [1, 2, 3, 0]]).as_matrix()
        position = history["position_world_m"]
        hubs = position[:, None] + self.arms @ rotations.transpose(0, 2, 1)
        normal = self.axes @ rotations.transpose(0, 2, 1)
        extent = self.radius * np.sqrt(np.maximum(0., 1 - normal**2))
        low = (hubs - extent).min(axis=(0, 1))
        high = (hubs + extent).max(axis=(0, 1))
        for start in range(0, len(position), 512):
            batch = slice(start, start + 512)
            body = position[batch, None] + self.vertices @ rotations[batch].transpose(0, 2, 1)
            low = np.minimum(low, body.min(axis=(0, 1)))
            high = np.maximum(high, body.max(axis=(0, 1)))
        center = (low + high) / 2
        half = np.maximum(high - low, 1e-6) * (2 / 3)
        return np.array([center - half, center + half])

    def mesh(self, frame):
        vertices = frame.position_m + self.vertices @ frame.rotation.T
        faces = np.split(vertices[self.indices], self.splits)
        colors = self.colors.copy()
        blade = self.radius * np.array([[0., -.05], [.45, -.13], [.94, -.06],
                                        [1., 0.], [.88, .07], [.36, .10], [0., .05]])
        for i, phase in enumerate(frame.phase_rad):
            c, s = np.cos(phase), np.sin(phase)
            offsets = blade @ [[c, s], [-s, c]] @ self.planes[i] @ frame.rotation.T
            faces.extend([frame.hubs_m[i] + offsets, frame.hubs_m[i] - offsets])
            colors.extend([frame.blade_colors[i]] * 2)
        return faces, colors


def split_surface(faces, elevation):
    """Keep the original face index for material lookup on both sides of the water."""
    vertices = np.concatenate(faces)
    clearance = vertices[:, 2] - elevation(vertices[:, :2])
    above, below = [], []
    start = 0
    for index, face in enumerate(faces):
        stop = start + len(face)
        depth = clearance[start:stop]
        start = stop
        if depth.min() >= 0:
            above.append((index, face))
            continue
        if depth.max() <= 0:
            below.append((index, face))
            continue
        dry, wet = [], []
        for i, point in enumerate(face):
            if depth[i-1] * depth[i] < 0:
                ratio = depth[i-1] / (depth[i-1] - depth[i])
                crossing = face[i-1] + ratio * (point - face[i-1])
                dry.append(crossing)
                wet.append(crossing)
            if depth[i] >= 0:
                dry.append(point)
            if depth[i] <= 0:
                wet.append(point)
        above.append((index, np.array(dry)))
        below.append((index, np.array(wet)))
    return above, below


def shadows(faces, elevation):
    """Project the already clipped, above-water faces vertically."""
    if not faces:
        return []
    points = np.concatenate(faces)
    points[:, 2] = elevation(points[:, :2])
    return np.split(points, np.cumsum(list(map(len, faces)))[:-1])

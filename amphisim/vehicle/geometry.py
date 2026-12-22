"""Batched kinematics of the rotor hubs and displacement section centers."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from amphisim.core.frames import rotation_WB
from amphisim.core.types import constant_array
from amphisim.core.types import BodyState
from amphisim.vehicle.definition import Geometry


@dataclass(frozen=True, slots=True, eq=False)
class Kinematics:
    R_WB: NDArray[np.float64]
    hub_W: NDArray[np.float64]
    hub_velocity_W: NDArray[np.float64]
    centers_W: NDArray[np.float64]
    section_velocity_W: NDArray[np.float64]
    hub_arm_B: NDArray[np.float64]
    section_arm_B: NDArray[np.float64]


def kinematics(geometry: Geometry, body: BodyState) -> Kinematics:
    """Evaluate all points from one pose, preserving the prepared ID order."""
    rotation = rotation_WB(body.quaternion_wxyz)
    position = np.asarray(body.position_W, dtype=np.float64)
    velocity = np.asarray(body.velocity_W, dtype=np.float64)
    angular_velocity = np.asarray(body.angular_velocity_B, dtype=np.float64)
    if position.shape != (3,) or velocity.shape != (3,) or angular_velocity.shape != (3,):
        raise ValueError("body position, velocity and angular velocity must be three-vectors")
    hubs, sections = geometry.hub_arm_B, geometry.section_arm_B
    return Kinematics(
        rotation,
        position + hubs @ rotation.T,
        velocity + np.cross(angular_velocity, hubs) @ rotation.T,
        position + sections @ rotation.T,
        velocity + np.cross(angular_velocity, sections) @ rotation.T,
        hubs,
        sections,
    )


@dataclass(frozen=True, slots=True, eq=False)
class DisplacementGeometry:
    """Sealed ellipsoid sections in the same order and COM frame as Geometry."""

    section_ids: tuple[str, ...]
    centers_B: NDArray[np.float64]
    volume_m3: NDArray[np.float64]
    shape_B_m2: NDArray[np.float64]

    @classmethod
    def reference(cls, geometry: Geometry, volume_m3: float, arm_volume_fraction: float):

        if not np.isfinite(volume_m3) or volume_m3 <= 0 or not 0 < arm_volume_fraction < 1:
            raise ValueError("reference displacement requires positive volume and an arm fraction in (0,1)")
        center = geometry.section_arm_B[0]
        rotor_xy = (geometry.hub_arm_B - center)[:, :2]
        radii = np.linalg.norm(rotor_xy, axis=1)
        axes = np.column_stack((rotor_xy / radii[:, None], np.zeros(4)))
        center_xy = (geometry.section_arm_B[1:] - center)[:, :2]
        long_axis = radii - np.linalg.norm(center_xy, axis=1)
        if not np.isfinite(axes).all() or np.any(long_axis <= 0):
            raise ValueError("reference arms require positive horizontal section lengths")
        volumes = volume_m3 * np.array([1 - arm_volume_fraction, *([arm_volume_fraction / 4] * 4)])
        a, b = radii[0] * np.array([0.5, 0.34])
        c = 3 * volumes[0] / (4 * np.pi * a * b)
        short_sq = 3 * volumes[1:] / (4 * np.pi * long_axis)
        shapes = np.empty((5, 3, 3))
        shapes[0] = np.diag([a*a, b*b, c*c])
        shapes[1:] = (short_sq[:, None, None] * np.eye(3)
                      + (long_axis**2 - short_sq)[:, None, None] * axes[:, :, None] * axes[:, None, :])
        return cls(geometry.section_ids, geometry.section_arm_B, constant_array(volumes), constant_array(shapes))

    @classmethod
    def explicit(cls, geometry: Geometry, semi_axes_m, orientation_wxyz):

        axes = np.asarray(semi_axes_m, dtype=float)
        orientations = np.asarray(orientation_wxyz, dtype=float)
        if (axes.shape != (5, 3) or orientations.shape != (5, 4)
            or not np.isfinite(axes).all() or np.any(axes < 0)):
            raise ValueError("explicit displacement requires five nonnegative finite ellipsoid dimensions")
        volumes = 4 * np.pi / 3 * np.prod(axes, axis=1)
        shapes = np.zeros((5, 3, 3))
        for i in np.flatnonzero(volumes > 0):
            rotation = rotation_WB(orientations[i])
            shapes[i] = (rotation * axes[i]**2) @ rotation.T
        return cls(geometry.section_ids, geometry.section_arm_B, constant_array(volumes), constant_array(shapes))


def replay_pose(position, q0, q1, ratio, arms):
    """Interpolate the archived pose and transform mount arms in their recorded order."""
    from amphisim.core.frames import unit_quaternion

    if q0 @ q1 < 0:
        q1 = -q1
    q = unit_quaternion((1 - ratio) * q0 + ratio * q1)
    rotation = rotation_WB(q)
    return q, rotation, position + arms @ rotation.T

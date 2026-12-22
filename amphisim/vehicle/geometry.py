"""Batched kinematics of the rotor hubs and displacement section centers."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from amphisim.core.frames import rotation_WB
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

"""Assemble adopted loads and wet inertia at the dry center of mass."""

import numpy as np
from numpy.typing import ArrayLike

from amphisim.core.types import BodyLoads, LoadTerms, constant_array, validate_extra_inertia



def assemble(
    *terms: LoadTerms, added_mass_kg: float = 0.0, added_inertia: ArrayLike | None = None,
    carried_mass_kg: float = 0.0, carried_inertia: ArrayLike | None = None,
) -> BodyLoads:
    """Sum adopted external loads. Dry weight and gyroscopic terms belong to the backend."""
    if not np.isfinite([added_mass_kg, carried_mass_kg]).all() or min(added_mass_kg, carried_mass_kg) < 0:
        raise ValueError("added and carried masses must be finite and nonnegative")
    if (added_mass_kg and added_inertia is not None) or (carried_mass_kg and carried_inertia is not None):
        raise ValueError("each inertia contribution must use either a scalar mass or a matrix")
    extra_inertia = np.zeros((6, 6))
    extra_inertia[np.arange(3), np.arange(3)] = added_mass_kg + carried_mass_kg
    for matrix, channel in ((added_inertia, "added_inertia"), (carried_inertia, "carried_inertia")):
        if matrix is not None:
            extra_inertia += validate_extra_inertia(matrix, channel)

    total_force, total_moment = np.zeros((2, 3))
    ids: set[str] = set()
    recorded = []
    for batch in terms:
        count = len(batch.ids)
        force, moment = np.asarray(batch.force_W, dtype=np.float64), np.asarray(batch.moment_B, dtype=np.float64)
        adopted = np.asarray(batch.adopted)
        if (force.shape != (count, 3) or moment.shape != force.shape or adopted.shape != (count,)
            or adopted.dtype != np.bool_ or len(batch.components) != count or len(batch.versions) != count):
            raise ValueError("load metadata, adoption flags and 3-vectors must align")
        if len(set(batch.ids)) != count or ids.intersection(batch.ids):
            raise ValueError("load term IDs must be unique")
        if not np.isfinite(force).all() or not np.isfinite(moment).all():
            raise ValueError(f"nonfinite load terms: {batch.ids}")
        ids.update(batch.ids)
        total_force += force[adopted].sum(axis=0)
        total_moment += moment[adopted].sum(axis=0)
        recorded.append(LoadTerms(batch.ids, batch.components, batch.versions,
                                  np.frombuffer(adopted.tobytes(), dtype=np.bool_),
                                  constant_array(force), constant_array(moment)))
    return BodyLoads(total_force, total_moment, extra_inertia, tuple(recorded))


def rotor_terms(
    rotor_ids: tuple[str, ...], R_WB: ArrayLike, hub_arm_B: ArrayLike,
    thrust_axis_B: ArrayLike, thrust_N: ArrayLike, torque_B: ArrayLike, *, version: str,
) -> LoadTerms:
    """Convert shaft thrust and signed reaction/offset torque into load rows."""
    count = len(rotor_ids)
    rotation = np.asarray(R_WB, dtype=np.float64)
    arms = np.asarray(hub_arm_B, dtype=np.float64)
    axes = np.asarray(thrust_axis_B, dtype=np.float64)
    thrust = np.asarray(thrust_N, dtype=np.float64)
    torque = np.asarray(torque_B, dtype=np.float64)
    if (rotation.shape != (3, 3) or thrust.shape != (count,)
        or any(vector.shape != (count, 3) for vector in (arms, axes, torque))):
        raise ValueError("rotor loads must align with rotor IDs and the body-to-world rotation")
    force_B = thrust[:, None] * axes
    return LoadTerms(tuple(f"rotor.{name}" for name in rotor_ids), rotor_ids, (version,) * count,
                     np.ones(count, dtype=np.bool_), force_B @ rotation.T,
                     np.cross(arms, force_B) + torque)


def angular_damping_term(
    inertia_B: ArrayLike, angular_velocity_B: ArrayLike, wet_fraction: float, *, sectional: bool,
) -> LoadTerms:
    """Build the damping moment from the adopted buoyancy fraction."""
    inertia = np.asarray(inertia_B, dtype=np.float64)
    omega = np.asarray(angular_velocity_B, dtype=np.float64)
    if inertia.shape != (3, 3) or omega.shape != (3,) or not np.isfinite(wet_fraction):
        raise ValueError("angular damping requires 3×3 inertia, a three-vector and finite wet fraction")
    rate = 0.5 if sectional else 0.5 + 2.0 * np.clip(wet_fraction, 0.0, 1.0)
    return LoadTerms(("damping",), ("hull",), ("v1",), [True], np.zeros((1, 3)),
                     (-rate * (inertia @ omega))[None, :])


def pulse_term(time_s: float, start_s: float, duration_s: float, moment_xy_B: ArrayLike) -> LoadTerms:
    """Build a roll/pitch disturbance with a sine-squared envelope."""
    moment = np.asarray(moment_xy_B, dtype=np.float64)
    if (moment.shape != (2,) or not np.isfinite(moment).all()
        or not np.isfinite([time_s, start_s, duration_s]).all() or duration_s < 0):
        raise ValueError("pulse requires finite roll/pitch moments and valid timing")
    active = duration_s > 0 and start_s < time_s < start_s + duration_s
    envelope = np.sin(np.pi * (time_s - start_s) / duration_s)**2 if active else 0.0
    return LoadTerms(("pulse",), ("hull",), ("v1",), [active], np.zeros((1, 3)),
                     [[*(moment * envelope), 0.0]])

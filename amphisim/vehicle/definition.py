"""Static geometry shared by all runs of a prepared vehicle."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from amphisim.core.types import constant_array


@dataclass(frozen=True, slots=True, eq=False)
class Geometry:
    """Ordered rotor and hull point geometry with arms relative to the dry COM."""

    rotor_ids: tuple[str, ...]
    section_ids: tuple[str, ...]
    hub_arm_B: NDArray[np.float64]
    section_arm_B: NDArray[np.float64]

    def __post_init__(self) -> None:
        for field, ids, count in (
            ("hub_arm_B", self.rotor_ids, 4), ("section_arm_B", self.section_ids, 5),
        ):
            arms = constant_array(getattr(self, field))
            if arms.shape != (count, 3) or len(ids) != count or len(set(ids)) != count:
                raise ValueError(f"{field} requires {count} points with unique IDs")
            object.__setattr__(self, field, arms)

    @classmethod
    def from_mounts(
        cls, rotor_ids: tuple[str, ...], rotor_positions_m: ArrayLike, center_of_mass_mount_m: ArrayLike,
        *, sections: tuple[tuple[str, ArrayLike], ...] | None = None,
    ) -> "Geometry":
        rotor_mounts = np.asarray(rotor_positions_m, dtype=np.float64)
        com_mount = np.asarray(center_of_mass_mount_m, dtype=np.float64)
        if rotor_mounts.shape != (4, 3) or com_mount.shape != (3,):
            raise ValueError("mount geometry requires four rotor positions and one COM position")
        if sections is None:
            section_ids = ("hull", *(f"arm_{rotor_id}" for rotor_id in rotor_ids))
            xy = rotor_mounts[:, :2]
            radii = np.linalg.norm(xy, axis=1)
            if np.any(radii == 0):
                raise ValueError("default arm geometry requires nonzero horizontal rotor radii")
            directions = xy / radii[:, None]
            # The reference hull ellipse uses 08-hydrodynamics.md ratios.
            a, b = radii[0] * np.array([0.5, 0.34])
            intersections = 1 / np.linalg.norm(directions / [a, b], axis=1)
            centers = np.zeros((5, 3))
            centers[1:, :2] = (0.5 * (radii + intersections))[:, None] * directions
        else:
            section_ids, mounts = zip(*sections) if sections else ((), ())
            centers = np.asarray(mounts, dtype=np.float64)
            if centers.shape != (5, 3):
                raise ValueError("explicit geometry requires five section centers")
        return cls(rotor_ids, section_ids, rotor_mounts - com_mount, centers - com_mount)


@dataclass(frozen=True, slots=True, eq=False)
class DryBody:
    """Validated rigid-body constants shared by all steps."""

    mass_kg: float
    inertia_B: NDArray[np.float64]
    gravity_mps2: float
    characteristic_length_m: float

    def __post_init__(self) -> None:
        values = (self.mass_kg, self.gravity_mps2, self.characteristic_length_m)
        if not np.isfinite(values).all() or self.mass_kg <= 0 or self.gravity_mps2 < 0 or self.characteristic_length_m <= 0:
            raise ValueError("dry mass and characteristic length must be positive, gravity nonnegative")
        inertia = np.asarray(self.inertia_B, dtype=np.float64)
        if inertia.shape != (3, 3) or not np.isfinite(inertia).all() or not np.allclose(
            inertia, inertia.T, rtol=0, atol=1e-12,
        ):
            raise ValueError("dry inertia must be a finite symmetric 3×3 matrix")
        inertia = (inertia + inertia.T) * 0.5
        if np.linalg.eigvalsh(inertia)[0] <= 0:
            raise ValueError("dry inertia must be positive definite")
        object.__setattr__(self, "inertia_B", constant_array(inertia))


@dataclass(frozen=True, slots=True, eq=False)
class ShaftLayout:
    """Body-frame thrust axes and rotation signs in the vehicle's fixed rotor order."""

    rotor_ids: tuple[str, ...]
    axis_B: ArrayLike
    spin: ArrayLike

    def __post_init__(self) -> None:
        ids = tuple(self.rotor_ids)
        axes = np.asarray(self.axis_B)
        spin = np.asarray(self.spin)
        if len(ids) != 4 or len(set(ids)) != 4:
            raise ValueError("shaft layout requires four unique rotor IDs")
        if (axes.shape != (4, 3) or axes.dtype.kind not in "fiu"
            or not np.allclose(np.linalg.norm(axes.astype(np.float64), axis=1), 1.0, rtol=0, atol=1e-12)):
            raise ValueError("shaft axes must be four finite unit vectors")
        if spin.shape != (4,) or spin.dtype.kind not in "fiu" or not np.all(np.isin(spin, [-1, 1])):
            raise ValueError("shaft spin must have four signs in {-1, +1}")
        object.__setattr__(self, "rotor_ids", ids)
        object.__setattr__(self, "axis_B", constant_array(axes))
        object.__setattr__(self, "spin", constant_array(spin))

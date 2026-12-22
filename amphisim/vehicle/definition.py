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

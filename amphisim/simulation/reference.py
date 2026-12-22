"""Constant reference for dry-air hover."""

from dataclasses import dataclass

from amphisim.core.types import Reference


@dataclass(frozen=True, slots=True)
class HoverReference:
    altitude_m: float
    yaw_rad: float

    def __call__(self, time_s: float) -> Reference:
        return Reference(time_s, [0, 0, self.altitude_m], [0, 0, 0], self.yaw_rad)

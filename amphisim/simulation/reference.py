"""Constant reference for dry-air hover."""

from dataclasses import dataclass

from amphisim.core.types import Reference


@dataclass(frozen=True, slots=True)
class HoverReference:
    altitude_m: float
    yaw_rad: float

    def __call__(self, time_s: float) -> Reference:
        return Reference(time_s, [0, 0, self.altitude_m], [0, 0, 0], self.yaw_rad)


@dataclass(frozen=True, slots=True)
class SmoothReference:
    initial_z_m: float
    target_z_m: float
    start_s: float
    duration_s: float
    yaw_rad: float

    def __call__(self, time_s: float) -> Reference:
        from math import cos, sin, tau

        fraction = min(1.0, max(0.0, (time_s - self.start_s) / self.duration_s))
        phase = tau * fraction
        displacement = self.target_z_m - self.initial_z_m
        z = self.initial_z_m + displacement * (fraction - sin(phase) / tau)
        vz = displacement * (1 - cos(phase)) / self.duration_s
        return Reference(time_s, [0, 0, z], [0, 0, vz], self.yaw_rad)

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


@dataclass(frozen=True, slots=True)
class LinearReference:
    initial_z_m: float
    target_z_m: float
    start_s: float
    duration_s: float
    yaw_rad: float
    initial_xy: tuple[float, float] = (0., 0.)
    delta_xy: tuple[float, float] = (0., 0.)
    instant: bool = False

    def __call__(self, time_s: float) -> Reference:
        elapsed = time_s - self.start_s
        if self.instant:
            fraction, rate = float(elapsed >= 0), 0.
        else:
            fraction = min(1., max(0., elapsed / self.duration_s))
            rate = 1 / self.duration_s if self.start_s <= time_s < self.start_s + self.duration_s else 0.
        dx, dy = self.delta_xy
        x, y = self.initial_xy
        dz = self.target_z_m - self.initial_z_m
        return Reference(time_s, [x + dx * fraction, y + dy * fraction, self.initial_z_m + dz * fraction],
                         [dx * rate, dy * rate, dz * rate], self.yaw_rad)

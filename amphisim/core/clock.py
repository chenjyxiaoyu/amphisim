"""Fixed-step clock parameters shared by simulation runs."""

from dataclasses import dataclass
from math import floor, isclose, isfinite


@dataclass(frozen=True, slots=True)
class FixedClock:
    dt_s: float
    intervals: int
    wake_stride: int
    control_stride: int = 1

    @classmethod
    def from_periods(cls, dt_s: float, duration_s: float, wake_period_s: float,
                     control_period_s: float | None = None) -> "FixedClock":
        ratio = 1.0 if control_period_s is None else control_period_s / dt_s
        if not isfinite(ratio) or ratio < 1 or not isclose(ratio, round(ratio), abs_tol=1e-9, rel_tol=0):
            raise ValueError("timing.control_period_s: control period must be a positive integer multiple of dt_s")
        return cls(dt_s, round(duration_s / dt_s), max(1, floor(wake_period_s / dt_s + 0.5)), round(ratio))

    @property
    def control_period_s(self) -> float:
        return self.control_stride * self.dt_s

    def time_s(self, step: int) -> float:
        return step * self.dt_s

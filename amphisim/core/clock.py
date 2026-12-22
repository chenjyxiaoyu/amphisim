"""Fixed-step clock parameters shared by simulation runs."""

from dataclasses import dataclass
from math import floor


@dataclass(frozen=True, slots=True)
class FixedClock:
    dt_s: float
    intervals: int
    wake_stride: int

    @classmethod
    def from_periods(cls, dt_s: float, duration_s: float, wake_period_s: float) -> "FixedClock":
        return cls(dt_s, round(duration_s / dt_s), max(1, floor(wake_period_s / dt_s + 0.5)))

    def time_s(self, step: int) -> float:
        return step * self.dt_s

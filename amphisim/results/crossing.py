"""Geometric zero crossings independent of load-direction debounce."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True, slots=True)
class Crossing:
    rotor_id: str
    time_s: float
    direction: str


def detect_crossings(time_s: ArrayLike, clearance_m: ArrayLike, rotor_ids: tuple[str, ...]) -> tuple[Crossing, ...]:
    times = np.asarray(time_s, dtype=float)
    heights = np.asarray(clearance_m, dtype=float)
    if (times.ndim != 1 or heights.shape != (times.size, len(rotor_ids))
        or len(set(rotor_ids)) != len(rotor_ids) or not np.isfinite(times).all()
        or not np.isfinite(heights).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("crossing history requires strictly increasing time and aligned finite clearances")
    events = []
    for rotor_id, channel in zip(rotor_ids, heights.T, strict=True):
        previous = zero = None
        for index, value in enumerate(channel):
            if value == 0:
                if zero is None:
                    zero = index
                continue
            if previous is not None and (value > 0) != (channel[previous] > 0):
                if zero is not None:
                    crossing = times[zero]
                else:
                    fraction = -channel[previous] / (value - channel[previous])
                    crossing = times[previous] + fraction * (times[index] - times[previous])
                events.append(Crossing(rotor_id, float(crossing), "exit" if value > 0 else "entry"))
            previous, zero = index, None
    return tuple(sorted(events, key=lambda event: event.time_s))

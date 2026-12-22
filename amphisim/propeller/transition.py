"""Per-rotor direction dwell and frozen deep-water reference candidates."""

from dataclasses import dataclass
from statistics import median

import numpy as np


@dataclass(frozen=True, slots=True)
class DirectionState:
    direction: str = "undecided"
    pending: str = "undecided"
    pending_since_s: float | None = None
    deep_since_s: float | None = None
    reference_rpm: float | None = None
    reference_valid: bool = False
    samples: tuple[tuple[float, float, float], ...] = ()
    deep_samples: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class DirectionSample:
    regime: str
    reason: str
    candidate: DirectionState


def _window(samples, current, tolerance=1e-12):
    cutoff = current[0] - 0.05
    # Retain one predecessor to confirm coverage on non-aligned clocks.
    start = 0
    while start + 1 < len(samples) and samples[start + 1][0] <= cutoff + tolerance:
        start += 1
    return (*samples[start:], current)


def classify(
    previous: DirectionState, *, time_s: float, clearance_m: float, wet_fraction: float,
    min_local_m: float, max_local_m: float, max_background_m: float,
    rpm: float, radius_m: float, band_m: float, clearance_rate_mps: float | None = None,
) -> DirectionSample:
    values = (time_s, clearance_m, wet_fraction, min_local_m, max_local_m, max_background_m,
              rpm, radius_m, band_m)
    if (not np.isfinite(values).all() or min_local_m > max_local_m or min(radius_m, band_m) <= 0
        or rpm < 0 or not 0 <= wet_fraction <= 1):
        raise ValueError("invalid direction sample")
    last = previous.samples[-1] if previous.samples else None
    if last is not None and time_s <= last[0]:
        raise ValueError("direction sample time must increase")
    if clearance_rate_mps is None:
        clearance_rate_mps = 0.0 if last is None else (clearance_m - last[1]) / (time_s - last[0])
    if not np.isfinite(clearance_rate_mps):
        raise ValueError("clearance rate must be finite")

    samples = _window(previous.samples, (time_s, clearance_m, wet_fraction))
    direction, pending, since = previous.direction, previous.pending, previous.pending_since_s
    wet_delta = 0.0 if last is None else wet_fraction - last[2]
    proposal = "undecided"
    if clearance_rate_mps > 0.01 and wet_delta <= 0:
        proposal = "exiting"
    elif clearance_rate_mps < -0.01 and wet_delta >= 0:
        proposal = "entering"
    reason = "held"
    if last is None and proposal != "undecided":
        direction, reason = proposal, "initial_rate"
    if proposal == direction or proposal == "undecided":
        pending, since = "undecided", None
    elif pending != proposal or since is None:
        pending, since = proposal, time_s
    elif time_s - since >= 0.005 - 1e-12:
        direction, pending, since, reason = proposal, "undecided", None, "dwell"
    if direction == "undecided" and time_s - samples[0][0] >= 0.05 - 1e-12:
        change = wet_fraction - samples[0][2]
        if abs(change) > 0.01 and change * (clearance_m - samples[0][1]) < 0:
            direction, reason = ("entering" if change > 0 else "exiting"), "window"

    deep_since = None
    deep_samples = ()
    ref, valid = previous.reference_rpm, previous.reference_valid
    if max_background_m <= -radius_m and wet_fraction == 1.0 and rpm > 0:
        deep_since = time_s if previous.deep_since_s is None else previous.deep_since_s
        deep_samples = _window(previous.deep_samples, (time_s, rpm))
        if time_s - deep_since >= 0.05 - 1e-12:
            ref = float(median(value for t, value in deep_samples if t >= time_s - 0.05 - 1e-12))
            valid = True
    regime = direction
    if min_local_m > band_m:
        regime = "dry"
    elif max_local_m < -max(1.5 * radius_m, band_m):
        regime = "submerged"
    return DirectionSample(regime, reason, DirectionState(
        direction, pending, since, deep_since, ref, valid, samples, deep_samples,
    ))

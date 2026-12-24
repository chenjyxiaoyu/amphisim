"""Per-rotor direction dwell and frozen deep-water reference candidates."""

from dataclasses import dataclass
from typing import TYPE_CHECKING
from statistics import median

import numpy as np

from .contact_release import contact_weights, release_limit
from .shallow_disk import targets, advance_weights

from amphisim.propeller.entry import (Cavitation, VentilationParams, cavitation_diagnostic,
                                     density_target, ventilation_factor, ventilation_target, wet_fraction)
from amphisim.propeller.exit import ExitCurve

if TYPE_CHECKING:
    from amphisim.propeller.model import PropellerMap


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

    @property
    def reference_source(self) -> str:
        if self.reference_valid:
            return "deep_window"
        return "estimated" if self.reference_rpm is not None and self.reference_rpm > 0 else "conservative_endpoint"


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


@dataclass(frozen=True, slots=True)
class TransitionLoads:
    T_N: np.ndarray
    Q_Nm: np.ndarray
    target: np.ndarray
    used: np.ndarray
    next_weight: np.ndarray
    fr: np.ndarray
    fr_outside: np.ndarray
    rpm_clipped: np.ndarray
    entry_outside: np.ndarray
    cavitation: Cavitation | None
    ventilation: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class DirectionalMemory:
    entering: tuple[float, float]
    exiting: tuple[float, float]
    dry_ceiling: bool = False

    def __post_init__(self):
        for scales in (self.entering, self.exiting):
            if np.shape(scales) != (2,) or not np.isfinite(scales).all() or min(scales) < 0:
                raise ValueError("directional memory needs two nonnegative scales per direction")

    def evaluate(self, target, previous, direction, clearance, radius, gravity, dt):
        if previous is None:
            return target.copy(), target.copy()
        previous = np.asarray(previous)
        if previous.shape != target.shape or not np.isfinite(previous).all() or np.any((previous < 0) | (previous > 1)):
            raise ValueError("invalid committed directional memory")
        direction = np.broadcast_to(direction, target.shape[:-1])
        scales = np.where((direction == "entering")[..., None], self.entering,
                          np.where((direction == "exiting")[..., None], self.exiting, 0.0))
        tau = scales * np.sqrt(radius / gravity)
        used = np.where(tau > 0, previous, target)
        if self.dry_ceiling:
            ceiling = np.clip(2 * (1 - np.maximum(clearance, 0) / radius), 0, 1)
            used = np.where(tau > 0, np.minimum(used, ceiling[..., None]), used)
        exponent = np.divide(-dt, tau, out=np.full_like(tau, -np.inf), where=tau > 0)
        candidate = used + (target - used) * -np.expm1(exponent)
        return used, candidate


def evaluate(
    propeller: "PropellerMap", curve: ExitCurve, rpm, reference_rpm, regime,
    clearance_m, dt_s: float, *, gravity_mps2: float = 9.80665,
    strategy: str = "edge", previous_weight=None, memory_scale: float = 0.0, coupled: bool = False,
    background_clearance_m=None, vortex_reference_m=0.0,
    ventilation: VentilationParams | None = None,
    disk_wet_fraction=None, air_load=None, load_target=None,
    directional_memory: DirectionalMemory | None = None, direction=None,
    contact_policy="legacy", disk_clearance=None, quadrature=None,
) -> TransitionLoads:
    """Evaluate hub loads at actual rpm; return memory separately for the next step."""
    rpm, h, ref, state = np.broadcast_arrays(np.asarray(rpm, dtype=float), np.asarray(clearance_m, dtype=float),
                                              np.asarray(reference_rpm, dtype=float), np.asarray(regime))
    if (not np.isfinite([dt_s, memory_scale]).all() or dt_s <= 0 or memory_scale < 0
        or np.any(rpm < 0) or not np.isin(state, ("dry", "submerged", "entering", "exiting", "undecided")).all()):
        raise ValueError("invalid transition state")
    radius, band = propeller.params.D / 2, propeller.params.band_m
    exit_h = h - vortex_reference_m if coupled else (h if background_clearance_m is None else background_clearance_m)
    exit_h = np.broadcast_to(exit_h, rpm.shape)
    diagnostic = None
    beta = None
    if ventilation is not None:
        diagnostic_h = np.where(state == "exiting", exit_h, h)
        wet = np.where(state == "dry", 0, wet_fraction(diagnostic_h, band))
        diagnostic = cavitation_diagnostic(ventilation, diagnostic_h, rpm, wet, radius_m=radius,
                                           gravity_mps2=gravity_mps2, water_density=propeller.water_density_kg_m3)
    if contact_policy == "shallow":
        load_target, floor, cap = targets(disk_clearance, quadrature, band, radius)
    elif contact_policy not in ("legacy", "release"):
        raise ValueError("unknown contact policy")
    if load_target is None:
        exit_weight, fr, outside = curve.target(exit_h, ref, radius_m=radius, gravity_mps2=gravity_mps2,
                                                band_m=band, strategy=strategy)
        if ventilation is None:
            entry, entry_outside = density_target(h, radius, band, propeller.air_density_kg_m3, propeller.water_density_kg_m3)
        else:
            beta = ventilation_factor(ventilation, h, radius)
            entry = ventilation_target(ventilation, h, wet, diagnostic, radius_m=radius,
                                       air_density=propeller.air_density_kg_m3, water_density=propeller.water_density_kg_m3, factor=beta)
            beta = np.where(state == "entering", beta, 1.)
            entry_outside = np.zeros_like(rpm, dtype=bool)
        scalar = np.where(state == "submerged", 1.0, np.where(state == "dry", 0.0, wet_fraction(h, band)))
        scalar = np.where(state == "entering", entry, scalar)
        if np.any(state == "undecided"):
            if disk_wet_fraction is None:
                raise ValueError("undecided direction requires a geometric disk wet fraction")
            disk = np.broadcast_to(np.asarray(disk_wet_fraction, dtype=float), rpm.shape)
            if not np.isfinite(disk).all() or np.any((disk < 0) | (disk > 1)):
                raise ValueError("invalid disk wet fraction")
            scalar = np.where(state == "undecided", disk, scalar)
        target = np.where((state == "exiting")[..., None], exit_weight, scalar[..., None])
        target = np.broadcast_to(target, (*rpm.shape, 2)).copy()
    else:
        target = np.asarray(load_target, dtype=float)
        if target.shape != (*rpm.shape, 2) or not np.isfinite(target).all() or np.any((target < 0) | (target > 1)):
            raise ValueError("invalid disk load target")
        fr = np.zeros_like(rpm)
        outside = entry_outside = np.zeros_like(rpm, dtype=bool)
    if contact_policy == "shallow":
        used, next_weight = advance_weights(target, floor, cap, previous_weight, dt=dt_s,
                                            radius=radius, gravity=gravity_mps2, scale=memory_scale)
    elif contact_policy == "release":
        limit = release_limit(disk_clearance.min(axis=1), band)
        target = np.minimum(target, limit[:, None])
        used, next_weight = contact_weights(target, previous_weight, h, radius, gravity_mps2,
                                             dt_s, memory_scale, limit)
    elif directional_memory is not None:
        used, next_weight = directional_memory.evaluate(
            target, previous_weight, state if direction is None else direction, h, radius, gravity_mps2, dt_s,
        )
    elif not coupled or memory_scale == 0 or previous_weight is None:
        used = target.copy()
        next_weight = target.copy()
    else:
        previous = np.asarray(previous_weight, dtype=float)
        if previous.shape != target.shape or not np.isfinite(previous).all() or np.any((previous < 0) | (previous > 1)):
            raise ValueError("previous rotor weights must match the target shape and lie in [0, 1]")
        ceiling = np.clip(2 * (1 - np.maximum(h, 0) / radius), 0, 1)
        used = np.minimum(previous, ceiling[..., None])
        tau = memory_scale * np.sqrt(radius / gravity_mps2) * (0.25 + 0.5 * (target > used))
        next_weight = used + (target - used) * (-np.expm1(-dt_s / tau))
    air = propeller.lookup(rpm, "air") if air_load is None else air_load
    water = propeller.lookup(rpm, "water")
    return TransitionLoads(air.T_N + used[..., 0] * (water.T_N - air.T_N),
                           air.Q_Nm + used[..., 1] * (water.Q_Nm - air.Q_Nm),
                           target, used, next_weight, fr, outside, air.rpm_clipped,
                           entry_outside & (state == "entering"), diagnostic, beta)


def vortex_targets(reference_rpm, background_clearance, detection_clearance, *, radius, band,
                   gravity, coefficient, up_cosine):
    """Vortex equilibrium and exit-reference pit from confirmed or estimated shaft reference."""
    fr = np.where(reference_rpm > 0, reference_rpm / 60 * np.sqrt(radius / gravity), .7)
    depth = coefficient * radius * np.minimum(1.5, fr)

    def window(clearance):
        top = np.clip((1.5 + clearance / radius) / .75, 0, 1)
        submerged = np.clip(-clearance / np.maximum(depth, band), 0, 1)
        return depth * top**2 * (3 - 2*top) * submerged**2 * (3 - 2*submerged)

    return window(background_clearance), .85 * window(detection_clearance) * up_cosine


def downwash_head(air_thrust, near_thrust, local_clearance, thrust_weight, *, width, band, density, gravity,
                  up_cosine, coupled):
    fraction = np.clip(.5 + local_clearance / (2 * band), 0, 1) * up_cosine
    if not coupled:
        fraction *= 1 - thrust_weight
    return np.maximum(0, fraction * air_thrust + near_thrust) / (np.pi * width**2 * density * gravity)

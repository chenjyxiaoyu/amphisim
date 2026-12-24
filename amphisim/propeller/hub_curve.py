"""Hub-clearance entry and Fr-scaled exit curves with transition memory."""

import numpy as np

from numpy.typing import ArrayLike

from .contact import ContactSample, ContactWeights
from .entry import Cavitation, VentilationParams, cavitation_diagnostic, wet_fraction


def density_target(clearance_m: ArrayLike, radius_m: float, band_m: float,
                   air_density: float, water_density: float) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(clearance_m, dtype=float)
    if not np.isfinite([radius_m, air_density, water_density]).all() or radius_m <= 0 or not 0 < air_density < water_density:
        raise ValueError("invalid entry density or radius")
    f = wet_fraction(h, band_m)
    depth = np.maximum(-h / radius_m, 0)
    beta = np.interp(depth, [0, .2, .8, 1.2, 1.8, 2.4, 3], [.1, .12, .30, .45, .65, .82, .93])
    beta += np.maximum(depth - 3, 0) * (.93 - .82) / .6
    wet_density = np.clip(water_density * beta, air_density, water_density)
    return f * (wet_density - air_density) / (water_density - air_density), depth > 2.981




def ventilation_factor(params: VentilationParams, clearance_m: ArrayLike, radius_m: float):
    h = np.asarray(clearance_m)
    depth_over_diameter = np.maximum(-h, 0) / (2 * radius_m)
    if params.ventilation == "typical":
        beta = np.interp(depth_over_diameter, [0, .1, .2, .4, .6, .9, 1.2, 1.5, 2, 3],
                         [.1, .12, .18, .30, .45, .65, .82, .93, .99, 1])
    else:
        beta = .12 if params.ventilation == "full" else 1.0
    return np.broadcast_to(np.asarray(beta), h.shape)


def ventilation_target(params: VentilationParams, clearance_m: ArrayLike, wet: ArrayLike,
                       diagnostic: Cavitation, *, radius_m: float,
                       air_density: float, water_density: float, factor=None) -> np.ndarray:
    if not np.isfinite([air_density, water_density, radius_m]).all() or not 0 < air_density < water_density or radius_m <= 0:
        raise ValueError("invalid ventilation density or radius")
    beta = ventilation_factor(params, clearance_m, radius_m) if factor is None else factor
    return np.clip(np.asarray(wet) * (water_density * beta * diagnostic.factor - air_density)
                   / (water_density - air_density), 0, 1)


def trim_weights(prop, h, crossing, ventilation, gravity, grid):
    radius, band = prop.params.D / 2, prop.params.band_m
    fraction = wet_fraction(h, band)
    if crossing == "entry":
        if ventilation is None:
            fraction, _ = density_target(h, radius, band, prop.air_density_kg_m3, prop.water_density_kg_m3)
        else:
            diagnostic = cavitation_diagnostic(ventilation, h, np.zeros(4), fraction,
                                               radius_m=radius, gravity_mps2=gravity,
                                               water_density=prop.water_density_kg_m3)
            fraction = ventilation_target(ventilation, h, fraction, diagnostic, radius_m=radius,
                                          air_density=prop.air_density_kg_m3, water_density=prop.water_density_kg_m3)
        fraction = np.where(h < -max(1.5 * radius, band), 1.0, fraction)
    weights = np.repeat(fraction[:, None], 2, axis=1)
    return weights


def weights(sample: ContactSample, propeller, curve, strategy, ventilation) -> ContactWeights:
    rpm, h, ref, state = sample.rpm, sample.hub, sample.reference_rpm, sample.regime
    exit_h, gravity_mps2, dt_s = sample.exit_height, sample.gravity, sample.dt_s
    previous_weight, memory_scale, coupled = sample.previous, sample.memory_scale, sample.coupled
    load_target, disk_wet_fraction = sample.load_target, sample.wet_fraction
    directional_memory, direction = sample.directional_memory, sample.direction
    radius, band = propeller.params.D / 2, propeller.params.band_m
    diagnostic, beta = sample.diagnostic, None
    if ventilation is not None:
        wet = np.where(state == "dry", 0, wet_fraction(np.where(state == "exiting", exit_h, h), band))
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
    if directional_memory is not None:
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
    return ContactWeights(target, used, next_weight, fr, outside, entry_outside, beta)

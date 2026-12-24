"""Evaluate a prescribed rotor crossing without integrating vehicle motion."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from amphisim.core.types import BodyState
from amphisim.environment.local_surface import SurfaceBatch, clearance_rates, sample
from amphisim.environment.water_surface import StillWater
from amphisim.propeller.disk import DiskGrid, DiskWetting, load_targets, still_water_wetting
from amphisim.propeller.entry import VentilationParams
from amphisim.propeller.transition import DirectionSample, DirectionState, TransitionLoads, classify, evaluate
from amphisim.results.crossing import Crossing, detect_crossings
from amphisim.simulation.build import PreparedModel
from amphisim.vehicle.geometry import kinematics


@dataclass(frozen=True, slots=True)
class PrescribedSample:
    time_s: float
    hub_surface: SurfaceBatch
    disk_surface: SurfaceBatch
    hub_clearance_m: tuple[np.ndarray, np.ndarray, np.ndarray]
    disk_wetting: DiskWetting
    directions: tuple[DirectionSample, ...]
    loads: TransitionLoads


def evaluate_prescribed(
    model: PreparedModel, curve, time_s: ArrayLike, bodies: Sequence[BodyState], rpm: ArrayLike,
    *, surface: StillWater = StillWater(), strategy: str = "edge", memory_scale: float = 0.0,
    coupled: bool = False, initial_reference_rpm: ArrayLike | None = None,
    ventilation: VentilationParams | None = None,
    weighting: str = 'model', rings: int = 4, sectors: int = 12, directional_memory=None,
) -> tuple[tuple[PrescribedSample, ...], tuple[Crossing, ...]]:
    """Sample static water, evaluate per-rotor memory candidates and score geometric events."""
    propeller = model.propeller_map
    if propeller is None:
        raise ValueError("prescribed crossing requires a prepared static propeller map")
    times = np.asarray(time_s, dtype=float)
    speeds = np.asarray(rpm, dtype=float)
    ids = model.shaft_layout.rotor_ids
    if (times.ndim != 1 or times.size == 0 or len(bodies) != times.size
        or speeds.shape != (times.size, len(ids)) or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0) or not np.isfinite(speeds).all() or np.any(speeds < 0)):
        raise ValueError("prescribed crossing requires ordered finite times, body states and aligned rotor speeds")
    refs = [None] * len(ids) if initial_reference_rpm is None else np.asarray(initial_reference_rpm, dtype=float)
    if initial_reference_rpm is not None and (refs.shape != (len(ids),) or not np.isfinite(refs).all() or np.any(refs < 0)):
        raise ValueError("estimated rotor references must be finite nonnegative RPM values")
    states = tuple(DirectionState(reference_rpm=ref) for ref in refs)
    radius, band = propeller.params.D / 2, propeller.params.band_m
    grid = DiskGrid.build(model.shaft_layout.axis_B, radius, propeller.params.hubR, rings=rings, sectors=sectors)
    if weighting not in ('model', 'area', 'radial'):
        raise ValueError('unknown disk load weighting')
    output = []
    history = []
    memory = None
    for k, (time, body, speed) in enumerate(zip(times, bodies, speeds, strict=True)):
        try:
            points = kinematics(model.geometry, body)
            disk_points, _ = grid.kinematics(points.R_WB, points.hub_W, points.hub_velocity_W, body.angular_velocity_B)
            hub_surface = sample(surface, points.hub_W, time)
            disk_surface = sample(surface, disk_points, time)
            hub_h = hub_surface.clearances(points.hub_W)
            disk_h = disk_surface.clearances(disk_points)
            _, _, rate = clearance_rates(hub_surface, points.hub_velocity_W)
            wetting = still_water_wetting(grid, points.R_WB, hub_h[2], disk_h[2], band)
            directions = tuple(classify(
                states[i], time_s=float(time), clearance_m=float(hub_h[2][i]),
                clearance_rate_mps=float(rate[i]), wet_fraction=float(wetting.wet_fraction[i]),
                min_local_m=float(wetting.sampled_min_clearance_m[i]), max_local_m=float(wetting.sampled_max_clearance_m[i]),
                max_background_m=float(disk_h[0][i].max()),
                rpm=float(speed[i]), radius_m=radius, band_m=band,
            ) for i in range(len(ids)))
            states = tuple(item.candidate for item in directions)
            # Advance the outgoing candidate over the next interval; use the model dt at the final sample.
            dt = times[k + 1] - time if k + 1 < times.size else model.clock.dt_s
            target = load_targets(grid, wetting, weighting)
            loads = evaluate(
                propeller, curve, speed, [state.reference_rpm or 0.0 for state in states],
                [item.regime for item in directions], hub_h[2], dt, gravity_mps2=model.dry_body.gravity_mps2,
                strategy=strategy, previous_weight=memory, memory_scale=memory_scale, coupled=coupled,
                contact=model.wet_step.contact if model.wet_step else None,
                disk_grid=grid, disk_clearance=disk_h[2], load_target=target, directional_memory=directional_memory,
                direction=[state.direction for state in states],
                background_clearance_m=hub_h[0], ventilation=ventilation, disk_wet_fraction=wetting.wet_fraction,
            )
            memory = loads.next_weight
            history.append(hub_h[2])
            output.append(PrescribedSample(float(time), hub_surface, disk_surface, hub_h, wetting, directions, loads))
        except (ValueError, ArithmeticError) as error:
            end = times[min(k+1, times.size-1)]
            raise ValueError(f"prescribed sample {k} [{time}, {end}] s: {error}") from error
    return tuple(output), detect_crossings(times, history, ids)

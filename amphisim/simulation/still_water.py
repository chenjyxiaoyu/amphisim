"""Compose the static-surface rotor and centered hull models for one sample."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from amphisim.environment.water_surface import StillWater
from amphisim.hydrodynamics.buoyancy import distributed_terms, immerse
from amphisim.core.types import LoadTerms
from amphisim.hydrodynamics.hull_loads import CentralHull, CentralLoads, evaluate_central
from amphisim.propeller.disk import DiskGrid, DiskWetting, load_targets, still_water_wetting
from amphisim.propeller.entry import Cavitation, VentilationParams
from amphisim.propeller.contact import ContactModel
from amphisim.propeller.transition import DirectionalMemory, DirectionSample, TransitionLoads, classify, evaluate
from amphisim.simulation.water import WaterModels, WaterStep, sample as sample_water
from amphisim.simulation.state import MediumState


@dataclass(frozen=True, slots=True)
class StillWaterBindings:
    hull: CentralHull
    contact: ContactModel
    curve: object | None
    grid: DiskGrid
    depth_law: str
    ventilation: VentilationParams | None
    empirical_film: bool
    water: WaterModels | None
    evaluate: Callable
    weighting: str = 'model'
    directional_memory: DirectionalMemory | None = None


@dataclass(frozen=True, slots=True)
class StillWaterDiagnostics:
    hub_clearance_m: np.ndarray
    disk: DiskWetting
    directions: tuple[DirectionSample, ...]
    detection: np.ndarray
    added_mass_kg: float
    hull_fraction: float
    water: WaterStep | None = None


@dataclass(frozen=True, slots=True)
class WetEvaluation:
    propeller: TransitionLoads
    disk: DiskWetting
    directions: tuple[DirectionSample, ...]
    buoyancy: LoadTerms
    hull: CentralLoads
    terms: tuple[LoadTerms, ...]
    local_clearance: np.ndarray
    detection_clearance: np.ndarray
    next_medium: MediumState | None = None
    water: WaterStep | None = None


def wave_evaluation(model, state, points, rpm, time_s, advance):
    water = sample_water(model, state, points, rpm, time_s, advance)
    return WetEvaluation(water.propeller, water.disk, water.directions, water.buoyancy, water.hull,
                         (water.buoyancy, *water.terms), water.local, water.detection, water.next_medium, water)


def buoyancy(model, points):
    count = len(model.geometry.section_ids)
    water = model.wet_step.water
    datum = water.surface.height_m if water is not None and isinstance(water.surface, StillWater) else 0.
    wet = immerse(model.displacement, points.R_WB, points.centers_W,
                  np.full(count, datum), np.zeros((count, 2)))
    terms = distributed_terms(wet, model.geometry.section_ids, points.R_WB,
                              model.wet_step.hull.water_density_kg_m3, model.dry_body.gravity_mps2)
    return wet, terms


def sample(model, state, points, rpm, time_s, advance):
    binding = model.wet_step
    prop = model.propeller_map
    radius, band = prop.params.D / 2, prop.params.band_m
    disk_points, _ = binding.grid.kinematics(points.R_WB, points.hub_W, points.hub_velocity_W,
                                            state.body.angular_velocity_B)
    clearance = points.hub_W[:, 2]
    disk = still_water_wetting(binding.grid, points.R_WB, clearance, disk_points[..., 2], band)
    representative = model.heave
    directions = tuple(classify(
        state.directions[i], time_s=time_s, clearance_m=float(clearance[i]),
        clearance_rate_mps=float(points.hub_velocity_W[i, 2]), wet_fraction=float(disk.wet_fraction[i]),
        min_local_m=float(disk.sampled_min_clearance_m[i]), max_local_m=float(disk.sampled_max_clearance_m[i]),
        max_background_m=float(disk_points[i, :, 2].max()), rpm=float(rpm[i]), radius_m=radius, band_m=band,
    ) for i in range(1 if representative else 4))
    count = len(directions)
    target = load_targets(binding.grid, disk, binding.weighting)
    previous = None if state.medium is None else state.medium.weights
    loads = evaluate(prop, binding.curve, rpm[:count], [item.candidate.reference_rpm or 0.0 for item in directions],
                     [item.regime for item in directions], clearance[:count], model.clock.dt_s,
                     gravity_mps2=model.dry_body.gravity_mps2, strategy=binding.depth_law,
                     ventilation=binding.ventilation, disk_wet_fraction=disk.wet_fraction[:count],
                     contact=binding.contact, disk_grid=binding.grid, disk_clearance=disk_points[:count, :, 2],
                     load_target=None if target is None else target[:count],
                     previous_weight=None if previous is None else previous[:count],
                     directional_memory=binding.directional_memory,
                     direction=[item.candidate.direction for item in directions])
    if representative:
        directions *= 4

        def repeat(channel):
            return np.repeat(channel, 4, axis=0)

        cav = loads.cavitation
        loads = TransitionLoads(
            repeat(loads.T_N), repeat(loads.Q_Nm), repeat(loads.target), repeat(loads.used),
            repeat(loads.next_weight), repeat(loads.fr), repeat(loads.fr_outside),
            repeat(loads.rpm_clipped), repeat(loads.entry_outside),
            None if cav is None else Cavitation(repeat(cav.sigma), repeat(cav.valid), repeat(cav.factor)),
        )
    wet, static = buoyancy(model, points)
    hull = evaluate_central(binding.hull, clearance_m=state.body.position_W[2],
                            velocity_W=state.body.velocity_W, angular_velocity_B=state.body.angular_velocity_B,
                            inertia_B=model.dry_body.inertia_B, previous_fraction=state.hull_fraction,
                            empirical_film=binding.empirical_film,
                            damping_fraction=float(wet.volume_m3.sum() / binding.hull.displacement_m3))
    return WetEvaluation(loads, disk, directions, static, hull, (static, hull.terms), clearance, clearance,
                         MediumState(weights=loads.next_weight) if binding.directional_memory else None)


def control_hydrostatics(model, observed_points, altitude_m):
    """Estimate forces from the observed pose and a calm datum."""
    _, loads = buoyancy(model, observed_points)
    hull = model.wet_step.hull
    water = model.wet_step.water
    datum = water.surface.height_m if water is not None and isinstance(water.surface, StillWater) else 0.
    u = np.clip(-(altitude_m - datum) / hull.half_height_m, -1., 1.)
    fraction = (1 + u)**2 * (2 - u) / 4
    added = hull.added_mass_coefficient * hull.water_density_kg_m3 * hull.displacement_m3 * fraction
    return float(loads.force_W[:, 2].sum()), float(added)

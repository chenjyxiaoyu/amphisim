"""Compose the static-surface rotor and centered hull models for one sample."""

from dataclasses import dataclass

import numpy as np

from amphisim.hydrodynamics.buoyancy import distributed_terms, immerse
from amphisim.hydrodynamics.hull_loads import CentralHull, evaluate_central
from amphisim.propeller.disk import DiskGrid, DiskWetting, still_water_wetting
from amphisim.propeller.entry import Cavitation, VentilationParams
from amphisim.propeller.exit import ExitCurve
from amphisim.propeller.transition import DirectionSample, TransitionLoads, classify, evaluate
from amphisim.simulation.water import WaterModels, WaterStep


@dataclass(frozen=True, slots=True)
class StillWaterBindings:
    hull: CentralHull
    curve: ExitCurve
    grid: DiskGrid
    depth_law: str
    ventilation: VentilationParams | None
    empirical_film: bool
    water: WaterModels | None = None


@dataclass(frozen=True, slots=True)
class StillWaterDiagnostics:
    hub_clearance_m: np.ndarray
    disk: DiskWetting
    directions: tuple[DirectionSample, ...]
    detection: np.ndarray
    added_mass_kg: float
    hull_fraction: float
    water: WaterStep | None = None


def buoyancy(model, points):
    count = len(model.geometry.section_ids)
    wet = immerse(model.displacement, points.R_WB, points.centers_W,
                  np.zeros(count), np.zeros((count, 2)))
    terms = distributed_terms(wet, model.geometry.section_ids, points.R_WB,
                              model.wet_step.hull.water_density_kg_m3, model.dry_body.gravity_mps2)
    return wet, terms


def sample(model, state, points, rpm, time_s):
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
    loads = evaluate(prop, binding.curve, rpm[:count], [item.candidate.reference_rpm or 0.0 for item in directions],
                     [item.regime for item in directions], clearance[:count], model.clock.dt_s,
                     gravity_mps2=model.dry_body.gravity_mps2, strategy=binding.depth_law,
                     ventilation=binding.ventilation, disk_wet_fraction=disk.wet_fraction[:count])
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
    return loads, disk, directions, static, hull

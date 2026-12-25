"""Own the fixed-step loop, its recording transaction and execution diagnostics."""

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from math import tau
import resource
import sys
from time import perf_counter_ns
from types import MappingProxyType
from typing import Literal

import numpy as np

from amphisim.results.assessment import assess
from amphisim.results.comparison import difference_window
from amphisim.results.recording import History, Recorder
from amphisim.results.schema import REGIME_CODE
from amphisim.simulation.dispatch import COMMAND_SOURCE
from amphisim.simulation.build import PreparedModel
from amphisim.simulation.checkpoint import Checkpoint, capture, restore
from amphisim.simulation.initialize import PlantStart, TrimReport, initialize
from amphisim.simulation.state import RunState
from amphisim.simulation.step import StepView, Workspace, step


@dataclass(frozen=True, slots=True)
class RunFailure:
    phase: str
    step: int
    time_s: float
    error_type: str
    message: str
    channel: str | None
    residual: float | None


@dataclass(frozen=True, slots=True)
class RunReport:
    """Stage wall times and the process high-water RSS since process start."""

    phase_ns: Mapping[str, int]
    peak_rss_bytes: int
    failure: RunFailure | None
    acceptance: dict | None
    failure_window: dict | None = None


@dataclass(frozen=True, slots=True)
class RunResult:
    status: Literal["complete", "cancelled", "failed"]
    last_valid_step: int | None
    final_state: RunState | None
    manifest: dict
    trim: TrimReport | None
    history: History | None
    report: RunReport
    initial_checkpoint: Checkpoint | None = None
    checkpoint: Checkpoint | None = None


def _sample_row(view: StepView) -> tuple[dict, tuple[str, ...]]:
    body = view.current.body
    bus = view.electrical.bus
    command = view.control_command
    loads = view.loads
    terms = loads.terms
    row = {
        "t": view.t_s,
        "position_world_m": body.position_W,
        "velocity_world_mps": body.velocity_W,
        "quaternion_wxyz": body.quaternion_wxyz,
        "omega_body_radps": body.angular_velocity_B,
        "height": view.kinematics.hub_W[:, 2],
        "rotor_position_world_m": view.kinematics.hub_W,
        "effective_duty": bus.effective_duty,
        "esc_loss_W": bus.esc_loss_W,
        "shaft_stop_Nm": view.electrical.shaft.stop_reaction_Nm,
        "shaft_drive_Nm": bus.drive_Nm,
        "effective_shaft_inertia_kg_m2": view.shaft_inertia_kg_m2,
        "reference_position_world_m": np.zeros(3) if view.reference is None else view.reference.position_W,
        "reference_velocity_world_mps": np.zeros(3) if view.reference is None else view.reference.velocity_W,
        "reference_valid": view.reference is not None,
        "current_limited": bus.current_limited,
        "command_rpm": np.zeros(4) if command is None else command.rpm,
        "inverse_requested_thrust_N": (np.zeros(4) if command is None or command.inverse_requested_thrust_N is None
                                      else command.inverse_requested_thrust_N),
        "target_thrust_N": np.zeros(4) if command is None else command.thrust_N,
        "target_thrust_clipped": (np.zeros(4, dtype=bool) if command is None or command.target_thrust_clipped is None
                                  else command.target_thrust_clipped),
        "rpm": view.current.shaft_speed_radps * (60 / tau),
        "rpm_clipped": view.propeller.rpm_clipped,
        "T": view.propeller.T_N,
        "Q": view.propeller.Q_Nm,
        "duty": view.duty,
        "control_updated": view.control_updated,
        "height_integral_m_s": view.current.height_integral_m_s,
        "I": bus.I_A,
        "Ibat": bus.pack_A,
        "bus": bus.bus_V,
        "bus_residual_V": bus.residual_V,
        "bus_converged": bus.converged,
        "step_load_torque_Nm": view.electrical.shaft.Qstep_Nm,
        "force_world_N": loads.force_W,
        "torque_body_Nm": loads.moment_B,
        "force_terms_world_N": np.concatenate([batch.force_W for batch in terms]),
        "moment_terms_body_Nm": np.concatenate([batch.moment_B for batch in terms]),
        "active_terms": np.concatenate([batch.adopted for batch in terms]),
        "effective_inertia": view.body_solution.effective_inertia,
        "acceleration_world_mps2": view.body_solution.acceleration_W,
        "solve_residual": view.body_solution.residual,
    }
    dispatch = view.current.dispatch
    status = view.control_status
    if dispatch is not None:
        row["height_integral_m_s"] = status.height_integral
    if view.record_schedule:
        stamps = view.observation_stamps or (None,) * 3
        row.update(
            measurement_sampled_s=[-1. if stamp is None else stamp.sampled_s for stamp in stamps],
            measurement_arrived_s=[-1. if stamp is None else stamp.arrived_s for stamp in stamps],
            control_source=COMMAND_SOURCE[view.control_source],
            control_held_since_s=view.held_since_s,
            control_has_interval=view.has_interval,
        )
    if view.extended_control:
        command = view.control_command
        allocated = command is not None and command.requested_wrench is not None
        row.update(
            reference_position_world_m=view.reference.position_W,
            reference_velocity_world_mps=view.reference.velocity_W,
            observation_time_s=view.observed_time_s,
            command_curve_weights=np.full((4, 2), -1.) if view.command_weights is None else view.command_weights,
            command_target_rpm=np.zeros(4) if command is None else command.rpm,
            command_target_thrust_N=np.zeros(4) if command is None else command.thrust_N,
            command_thrust_limit_N=command.thrust_limit if allocated else np.zeros(4),
            requested_wrench=command.requested_wrench if allocated else np.zeros(4),
            allocated_wrench=command.achieved_wrench if allocated else np.zeros(4),
            allocation_stage=command.allocation_stage if allocated else -1,
            allocation_yaw_degenerate=allocated and command.yaw_degenerate,
            allocation_candidate_bus_V=command.candidate_bus_V if allocated else 0.,
            allocation_candidate_current_A=command.candidate_current_A if allocated else np.zeros(4),
            recovering=view.recovery_active,
            horizontal_force_demand_world_N=np.zeros(2) if view.horizontal_force_demand_W is None else view.horizontal_force_demand_W,
            xy_engagement=status.engagement,
            desired_thrust_axis_world=np.zeros(3) if view.desired_axis_W is None else view.desired_axis_W,
            priority_integrals_m_s=[*status.xy_integral, status.height_integral if status.priority_active else 0.],
        )
    wet = view.wet_diagnostics
    if wet is not None:
        cavitation = view.propeller.cavitation
        row.update(height=wet.hub_clearance_m,
                   cavitation_sigma=np.zeros(4) if cavitation is None else np.where(cavitation.valid, cavitation.sigma, 0.),
                   cavitation_sigma_valid=np.zeros(4, dtype=bool) if cavitation is None else cavitation.valid,
                   cavitation_factor=np.ones(4) if cavitation is None else cavitation.factor,
                   entry_depth_outside_history=view.propeller.entry_outside,
                   ventilation_factor=np.ones(4) if view.propeller.ventilation is None else view.propeller.ventilation)
        command = view.control_command
        limited = np.zeros(4, dtype=bool) if command is None else command.limited
        row.update({
            "height_background_m": wet.hub_clearance_m, "height_local_m": wet.hub_clearance_m,
            "disk_wet_fraction": wet.disk.wet_fraction, "disk_min_clearance_m": wet.disk.min_clearance_m,
            "disk_max_clearance_m": wet.disk.max_clearance_m, "wet_detection": wet.detection,
            "ref_valid": [item.candidate.reference_valid for item in wet.directions],
            "wet_reference_rpm": [item.candidate.reference_rpm or 0.0 for item in wet.directions],
            "regime": [REGIME_CODE[item.regime] for item in wet.directions],
            "weight_target": view.propeller.target, "weight_used": view.propeller.used,
            "exit_fr_outside": view.propeller.fr_outside & np.array([item.regime == "exiting" for item in wet.directions]),
            "added_mass_kg": wet.added_mass_kg, "hull_displaced_fraction": wet.hull_fraction,
            "reference_position_world_m": view.reference.position_W,
            "command_limited": limited, "limit_reason": np.full(4, 2) if command is None else limited.astype(int),
        })
        water = wet.water
        if water is not None:
            frame = view.current.medium.frame
            _record_water(row, view, water)
            row.update(
                height=water.local, height_background_m=water.background, height_local_m=water.local,
                height_detection_m=water.detection, clearance_rate_mps=water.path_rate,
                wake_frame_step=-1 if frame is None else frame.step,
                wake_frame_center_m=np.zeros(2) if frame is None else frame.center_m,
                wake_head_m=water.head, wake_frame_correction_m=water.frame_correction,
                vortex_depth_m=view.current.medium.vortex_depth,
                next_vortex_depth_m=water.next_medium.vortex_depth,
                weight_next=view.propeller.next_weight, carried_water_kg=water.carried_mass,
                hull_pickup_kg=water.pickup, blade_film_mass_kg=water.film.mass_kg,
                blade_film_inertia_kg_m2=water.film.inertia_kg_m2, blade_film_torque_Nm=water.film.torque_Nm,
                near_thrust_N=water.near.thrust_increment_N, near_torque_Nm=water.near.torque_increment_Nm,
                near_outside=water.near.height_clipped | water.near.loading_clipped,
                near_water_applicable=water.near.applicable,
            )
    return row, tuple(term_id for batch in terms for term_id in batch.ids)


def _record_water(row, view, water):
    body = view.current.body
    center = water.center_flow
    retained = next((term for term in water.terms if term.ids[0].startswith("hull_film.retained.")), None)
    weight = -water.retained_mass * water.gravity
    film_force = np.zeros_like(weight) if retained is None else retained.force_W[:, 2]
    downwash = water.background - water.detection
    previous = view.current.medium
    film_wetness = water.disk.wet_fraction if previous.film_wetness is None else previous.film_wetness
    row.update(
        wake_pit_depth_m=np.maximum(-downwash, 0.),
        vortex_width_m=np.full(4, water.vortex_width),
        air_wake_force_N=water.head * (np.pi * water.width**2 * water.density * water.gravity),
        near_water_thrust_gain=1 + np.divide(water.near.thrust_increment_N, water.air_thrust,
                                            out=np.zeros(4), where=water.air_thrust != 0),
        near_water_torque_gain=1 + np.divide(water.near.torque_increment_Nm, water.air_torque,
                                            out=np.zeros(4), where=water.air_torque != 0),
        wake_width_m=water.width, wake_nd_height_m=downwash, vortex_target_depth_m=water.vortex_equilibrium,
        analytic_wake_depth_m=previous.wake_depth,
        vortex_reference_depth_m=np.broadcast_to(water.vortex_reference, (4,)),
        local_water_elevation_center_m=water.center_local_eta,
        water_elevation_center_m=center.eta_m,
        water_elevation_rate_along_path_mps=center.eta_rate_mps + center.slope @ body.velocity_W[:2],
        water_surface_slope_center_xy=center.slope,
        water_relative_velocity_center_xy_mps=(body.velocity_W - center.velocity_W)[:2],
        water_velocity_center_world_mps=center.velocity_W,
        water_acceleration_center_world_mps2=center.acceleration_W,
        water_surface_slope_rotor_xy=water.hub_background_slope,
        water_surface_slope_float_xy=water.section_flow.slope, water_elevation_float_m=water.section_flow.eta_m,
        wet_fraction_sections=water.immersed.fraction, wet_volume_sections_m3=water.immersed.volume_m3,
        wet_centroid_sections_body_m=water.immersed.centroid_B, clearance_sections_m=water.section_clearance,
        hydro_added_inertia_6x6=np.zeros((6, 6)) if water.added_matrix is None else water.added_matrix,
        blade_film_wetness=film_wetness if water.blade_film_enabled else np.zeros(4),
        hull_film_mass_sections_kg=water.retained_mass, hull_film_weight_sections_N=weight,
        hull_film_pickup_sections_N=film_force - weight,
    )


def _failure(error: Exception, phase: str, index: int, time_s: float) -> RunFailure:
    residual = getattr(error, "residual", getattr(error, "residual_V", getattr(error, "residual_Nm", None)))
    return RunFailure(phase, index, time_s, type(error).__name__, str(error),
                      getattr(error, "channel", None), residual)


def simulate(
    model: PreparedModel, *, progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None, record: bool = True,
    recorder_factory: Callable[[int], Recorder] = Recorder,
    resume: Checkpoint | None = None,
    plant_start: PlantStart | None = None,
    on_checkpoint: Callable[[Checkpoint], None] | None = None,
    on_sample: Callable[[StepView], None] | None = None,
) -> RunResult:
    """Run from trim through the final sample, publishing each candidate after its write."""
    if model.air_step is None:
        raise ValueError("simulation requires prepared runtime bindings")
    if resume is not None and plant_start is not None:
        raise ValueError("choose either a shared plant start or a restart")
    restored = None if resume is None else restore(model, resume)
    if on_checkpoint is not None and model.model_digest is None:
        raise ValueError("checkpoints require a versioned crossing model")
    first = 0 if restored is None else restored.step
    started = perf_counter_ns()
    phase_ns = dict.fromkeys(("initialize", "record_setup", "cancel_check", "step", "record",
                              "commit", "progress", "history", "assessment", "checkpoint", "control_compute", "total"), 0)

    def timed(phase: str, action, *args, **kwargs):
        start = perf_counter_ns()
        try:
            return action(*args, **kwargs)
        finally:
            phase_ns[phase] += perf_counter_ns() - start

    manifest = model.manifest()
    manifest["recording_enabled"] = record
    manifest["first_sample_step"] = first
    manifest["rotor_ids"] = list(model.geometry.rotor_ids)
    intervals = model.clock.intervals
    workspace = Workspace()
    recorder = None
    state = None
    trim = None
    history = None
    last_valid = None
    failure = None
    status: Literal["complete", "cancelled", "failed"] = "complete"
    index = first
    initial_checkpoint = None
    phase = "initialize"
    try:
        if restored is None:
            state, trim = timed(phase, initialize, model, plant_start=plant_start)
        else:
            state = restored
        if model.control is not None:
            manifest["control_initial"] = {
                "step": state.step, "held_duty": state.duty.tolist(), "held_since_s": state.dispatch.held_since_s,
                "state": model.control.encode_state(state.dispatch.controller_state),
                "portable_resume": True,
            }
        if model.model_digest is not None:
            initial_checkpoint = capture(model, state)
        if record:
            phase = "record_setup"
            created = timed(phase, recorder_factory, intervals - first + 1)
            if not isinstance(created, Recorder):
                raise TypeError("recorder_factory must return a Recorder")
            recorder = created

        for index in range(first, intervals + 1):
            phase = "cancel_check"
            if cancelled is not None and timed(phase, cancelled):
                status = "cancelled"
                break

            phase = "step"
            advances = index < intervals
            view, candidate = timed(phase, step, model, state, None, workspace, advance=advances)

            if recorder is not None:
                phase = "record"
                row, ids = timed(phase, _sample_row, view)
                timed(phase, recorder.write, index - first, row, ids)
                if index == first and model.wet_step is not None:
                    manifest["load_terms"] = [
                        {"id": name, "component": component, "version": version}
                        for batch in view.loads.terms
                        for name, component, version in zip(batch.ids, batch.components, batch.versions, strict=True)
                    ]

            if on_sample is not None:
                phase = "record"
                timed(phase, on_sample, view)

            commit_started = perf_counter_ns()
            state = candidate
            phase_ns["control_compute"] += view.control_compute_ns
            last_valid = index
            phase_ns["commit"] += perf_counter_ns() - commit_started
            if advances and on_checkpoint is not None:
                phase = "checkpoint"
                timed(phase, on_checkpoint, capture(model, state))
            if advances and progress is not None:
                phase = "progress"
                timed(phase, progress, state.step, intervals)
    except Exception as error:
        status = "failed"
        failure = _failure(error, phase, index, model.clock.time_s(index))

    if recorder is not None:
        try:
            count = 0 if last_valid is None else last_valid - first + 1
            finished = timed("history", recorder.finish, count)
            if finished.sample_count != count:
                raise ValueError("finished history does not match the committed sample count")
            manifest["history"] = timed("history", finished.describe)
            history = finished
        except Exception as error:
            status = "failed"
            if failure is None:
                failure = _failure(error, "history", index, model.clock.time_s(index))
    acceptance = None
    if history is not None or status != "complete":
        snapshot = {
            "status": status, "last_valid_step": last_valid,
            "runtime": {"dt_s": model.clock.dt_s, "intervals": intervals, "first_sample_step": first},
            "resolved_config": manifest,
            "trim": None if trim is None else asdict(trim),
            "failure": None if failure is None else asdict(failure),
        }
        try:
            acceptance = timed("assessment", assess, {} if history is None else history.arrays, snapshot)
        except (ValueError, np.linalg.LinAlgError) as error:
            status = "failed"
            if failure is None:
                failure = _failure(error, "assessment", index, model.clock.time_s(index))
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_bytes = int(peak_rss if sys.platform == "darwin" else peak_rss * 1024)
    phase_ns["total"] = perf_counter_ns() - started
    window = None
    if model.wet_step is not None:
        anomaly = asdict(failure) if failure is not None else (acceptance or {}).get("first_failure")
        if anomaly is not None and anomaly.get("step") is not None:
            window = difference_window(anomaly["step"] - first,
                                       channel=anomaly.get("channel") or anomaly.get("check") or anomaly["phase"],
                                       committed={} if history is None else history.arrays)
            window["first_sample_step"] = first
    report = RunReport(MappingProxyType(phase_ns), peak_rss_bytes, failure, acceptance, window)
    checkpoint = None
    if model.model_digest is not None and state is not None and last_valid != intervals:
        checkpoint = capture(model, state)
    return RunResult(status, last_valid, state, manifest, trim, history, report, initial_checkpoint, checkpoint)

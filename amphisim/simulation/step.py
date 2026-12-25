"""Evaluate a physics sample and construct its validated next-state candidate."""

from dataclasses import dataclass, replace, field
from functools import partial
from math import tau

import numpy as np
from numpy.typing import NDArray

from amphisim.control.command import AirCommand
from amphisim.control.observations import Observation, filtered_wet
from amphisim.core.control_port import ControlFrame, ControlStatus, Decision, Stamp
from amphisim.core.types import BodyLoads, BodySolution, BodyState, Reference, constant_array
from amphisim.motor import ElectricalStep, advance as advance_motor
from amphisim.propeller import PropellerLoad
from amphisim.simulation.still_water import StillWaterDiagnostics
from amphisim.propeller.transition import TransitionLoads
from amphisim.core.control_port import duty_vector
from amphisim.simulation.dispatch import ScheduledCommand, schedule
from amphisim.simulation.state import RunState
from amphisim.vehicle.assembly import assemble, rotor_terms
from amphisim.vehicle.geometry import Kinematics, kinematics


@dataclass(slots=True, eq=False)
class Workspace:
    """Run-local scratch space. Use one instance per concurrent caller."""

    _shaft_rpm: NDArray[np.float64] = field(init=False, default_factory=lambda: np.empty(4))


@dataclass(frozen=True, slots=True, eq=False)
class StepView:
    """Current-time sample, with independent numerical outputs for handoff to a recorder."""

    t_s: float
    current: RunState
    reference: Reference | None
    kinematics: Kinematics
    propeller: PropellerLoad | TransitionLoads
    observation: Observation | None
    duty: NDArray[np.float64]
    electrical: ElectricalStep
    loads: BodyLoads
    body_solution: BodySolution
    control_updated: bool
    control_command: AirCommand | None
    wet_diagnostics: StillWaterDiagnostics | None = None
    observed_time_s: float = -1.
    command_weights: np.ndarray | None = None
    desired_axis_W: np.ndarray | None = None
    recovery_active: bool = False
    extended_control: bool = False
    horizontal_force_demand_W: np.ndarray | None = None
    shaft_inertia_kg_m2: np.ndarray | None = None
    load_evidence: tuple | None = None
    observed_wet_switch: tuple[bool, ...] | None = None
    observation_stamps: tuple[Stamp | None, ...] = ()
    control_source: str = "fixed"
    control_frame: ControlFrame | None = None
    control_decision: Decision | None = None
    held_since_s: float = 0.
    has_interval: bool = True
    control_status: ControlStatus = ControlStatus()
    record_schedule: bool = False
    control_compute_ns: int = 0


class StepError(RuntimeError):
    def __init__(self, step_index: int, time_s: float, channel: str, residual: float):
        self.step = step_index
        self.time_s = time_s
        self.channel = channel
        self.residual = residual
        super().__init__(f"{channel} failed step validation at step={step_index} t={time_s:g}s residual={residual:g}")


def _validate_body(body: BodyState, index: int, time_s: float, channel: str) -> None:
    for value, shape in (
        (body.position_W, (3,)), (body.velocity_W, (3,)),
        (body.quaternion_wxyz, (4,)), (body.angular_velocity_B, (3,)),
    ):
        array = np.asarray(value)
        if array.shape != shape or not np.isfinite(array).all():
            raise StepError(index, time_s, channel, float("inf"))
    norm_error = abs(np.linalg.norm(body.quaternion_wxyz) - 1)
    if not norm_error <= 1e-10:
        raise StepError(index, time_s, channel, float(norm_error))


def bind_plant_step(model):
    """Validate a replay binding once, before evaluating any samples."""
    if (model.physical_digest is None or model.control is not None
            or model.legacy_policy is not None or model.sensor is not None):
        raise ValueError("issued duty replay requires a physical-only binding")
    return partial(_step, model)


def step(model, state: RunState, reference: Reference | None, workspace: Workspace, *, advance: bool):
    """Evaluate a normal closed-loop or prescribed sample."""
    return _step(model, state, reference, workspace, advance=advance)


def _step(
    model, state: RunState, reference: Reference | None, workspace: Workspace, *,
    advance: bool, issued_duty=None,
) -> tuple[StepView, RunState]:
    """Evaluate t[k] and return a candidate for k+1, or the same state for a sample-only call."""
    bindings = model.air_step
    if bindings is None:
        raise ValueError("single stepping requires prepared runtime bindings")
    index = state.step
    if index > model.clock.intervals or (advance and index == model.clock.intervals):
        raise ValueError("cannot advance beyond the configured final sample")
    time_s = model.clock.time_s(index)
    if reference is None and model.reference is not None:
        reference = model.reference(time_s)
    if reference is not None and not np.isclose(reference.t_s, time_s, atol=1e-12, rtol=0):
        raise ValueError("reference time must match the current sample")
    dt_s = model.clock.dt_s

    _validate_body(state.body, index, time_s, "body_state")
    points = kinematics(model.geometry, state.body)
    speed = state.shaft_speed_radps
    if speed.shape != (4,):
        raise ValueError("shaft speed must have four channels")
    invalid = np.flatnonzero(~np.isfinite(speed) | (speed < 0))
    if invalid.size:
        raise StepError(index, time_s, model.geometry.rotor_ids[invalid[0]], float("inf"))
    np.multiply(speed, 60 / tau, out=workspace._shaft_rpm)
    wet = model.wet_step is not None
    diagnostics = None
    extra_mass = 0.0
    wet_detection = state.wet_detection
    directions = state.directions
    valid = state.wet_reference_valid
    hull_fraction = state.hull_fraction
    wet_switch = np.zeros(4, dtype=bool)
    version = "static_air"
    medium = state.medium
    added_matrix = film_inertia = None
    carried_mass = 0.
    if wet:
        wet_loads = model.wet_step.evaluate(model, state, points, workspace._shaft_rpm, time_s, advance)
        propeller, buoyancy, hull = wet_loads.propeller, wet_loads.buoyancy, wet_loads.hull
        terms, medium = wet_loads.terms, wet_loads.next_medium
        water = wet_loads.water
        if water is not None:
            added_matrix, carried_mass = water.added_matrix, water.carried_mass
            film_inertia = water.film.inertia_kg_m2
        extra_mass = hull.added_mass_kg
        directions = tuple(item.candidate for item in wet_loads.directions)
        valid = np.array([item.reference_valid for item in directions])
        hull_fraction = hull.displaced_fraction
        wet_switch = wet_loads.detection_clearance < 0
        wet_detection = filtered_wet(wet_detection, wet_switch, model.wet_detection_alpha)
        diagnostics = StillWaterDiagnostics(wet_loads.local_clearance, wet_loads.disk, wet_loads.directions,
                                            wet_detection, extra_mass, hull_fraction, water)
        version = "still_transition_v1" if water is None else "wave_transition_v1"
    else:
        propeller = bindings.lookup_air(workspace._shaft_rpm)
        terms = (bindings.damping_load(state.body.angular_velocity_B),)
    pulse = model.pulse_load(time_s)

    if issued_duty is None:
        control = schedule(model, state, reference,
                           wet_loads.detection_clearance if wet else np.ones(4),
                           wet_detection, float(buoyancy.force_W[:, 2].sum()) if wet else 0., extra_mass)
    else:
        control = ScheduledCommand(duty_vector(issued_duty), state.sensor, None, None, (), "fixed", False)
    duty = state.duty if control.duty is state.duty else constant_array(control.duty)
    electrical = advance_motor(
        duty, speed, propeller.Q_Nm, dt_s, model.powertrain, model.shaft_layout,
        previous_bus_V=state.previous_bus_V, step=index, time_s=time_s,
        solve_bus=bindings.solve_bus, representative=model.heave, film_inertia_kg_m2=film_inertia,
    )
    rotor = rotor_terms(model.geometry.rotor_ids, points.R_WB, model.geometry.hub_arm_B,
                        model.shaft_layout.axis_B, propeller.T_N, electrical.shaft.reaction_torque_B_Nm,
                        version=version)
    loads = assemble(rotor, *terms, pulse, added_mass_kg=extra_mass, added_inertia=added_matrix, carried_mass_kg=carried_mass)
    body = model.body_solver(model.dry_body, state.body, loads, dt_s, step=index, advance=advance)

    bus = electrical.bus
    if (not bus.converged or not abs(bus.residual_V) < 1e-8
        or not np.isfinite([bus.bus_V, bus.pack_A]).all()
        or not np.isfinite(bus.I_A).all()):
        raise StepError(index, time_s, "shared_bus", bus.residual_V)
    next_body = body.next_body
    if (not 0 <= body.residual <= 1e-10
        or not np.isfinite([body.acceleration_W, body.angular_acceleration_B]).all()
        or (next_body is not None) != advance):
        raise StepError(index, time_s, "rigid_body", body.residual)

    if next_body is not None:
        _validate_body(next_body, index, time_s, "body_candidate")

    stamp = (control.stamps[1] if control.stamps else None)
    observed_time = (-1. if control.observation is None else time_s) if stamp is None else stamp.sampled_s
    view = StepView(time_s, state, reference, points, propeller, control.observation, duty, electrical, loads, body,
                    control.updated, control.command, diagnostics, observed_time, control.weights, control.axis,
                    control.recovering, control.extended, control.horizontal,
                    model.powertrain.shaft_inertia_kg_m2 if film_inertia is None
                    else model.powertrain.shaft_inertia_kg_m2 + film_inertia, control.evidence, control.switches,
                    control.stamps, control.source, control.frame, control.decision, control.held_since_s, advance, control.status, model.sensor is not None, control.compute_ns)
    if next_body is None:
        return view, state
    candidate = RunState(next_body, electrical.shaft.omega_next_radps, duty,
                         valid, step=index + 1, previous_bus_V=electrical.bus.bus_V,
                         height_integral_m_s=control.integral, directions=directions,
                         hull_fraction=hull_fraction, wet_detection=wet_detection, medium=medium,
                         priority=control.priority, sensor=control.sensor, load_estimate=control.estimate,
                         dispatch=control.dispatch,
                         legacy_held_since_s=control.held_since_s if control.dispatch is None else 0.)
    return view, candidate

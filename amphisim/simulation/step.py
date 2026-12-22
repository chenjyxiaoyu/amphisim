"""Evaluate a physics sample and construct its validated next-state candidate."""

from dataclasses import dataclass, field
from math import tau

import numpy as np
from numpy.typing import NDArray

from amphisim.control.command import AirCommand
from amphisim.control.observations import Observation
from amphisim.core.types import BodyLoads, BodySolution, BodyState, Reference, constant_array
from amphisim.motor import ElectricalStep, advance as advance_motor
from amphisim.propeller import PropellerLoad
from amphisim.simulation.still_water import StillWaterDiagnostics, sample as sample_still
from amphisim.propeller.transition import TransitionLoads
from amphisim.simulation.state import RunState
from amphisim.simulation.water import sample as sample_water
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
    observation: Observation
    duty: NDArray[np.float64]
    electrical: ElectricalStep
    loads: BodyLoads
    body_solution: BodySolution
    control_updated: bool
    control_command: AirCommand | None
    wet_diagnostics: StillWaterDiagnostics | None = None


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


def step(
    model, state: RunState, reference: Reference | None, workspace: Workspace, *,
    advance: bool,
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
    pid_options = {}
    version = "static_air"
    medium = state.medium
    water = added_matrix = film_inertia = None
    carried_mass = 0.
    if wet:
        if model.wet_step.water is None:
            propeller, disk, samples, buoyancy, hull = sample_still(model, state, points, workspace._shaft_rpm, time_s)
            terms = (buoyancy, hull.terms)
            detection_clearance = clearance = points.hub_W[:, 2]
        else:
            water = sample_water(model, state, points, workspace._shaft_rpm, time_s, advance)
            propeller, disk, samples = water.propeller, water.disk, water.directions
            buoyancy, hull = water.buoyancy, water.hull
            terms = (buoyancy, *water.terms)
            added_matrix, carried_mass = water.added_matrix, water.carried_mass
            detection_clearance, clearance = water.detection, water.local
            film_inertia = water.film.inertia_kg_m2
            medium = water.next_medium
        extra_mass = hull.added_mass_kg
        directions = tuple(item.candidate for item in samples)
        valid = np.array([item.reference_valid for item in directions])
        hull_fraction = hull.displaced_fraction
        wet_detection = wet_detection + ((detection_clearance < 0) - wet_detection) * model.wet_detection_alpha
        diagnostics = StillWaterDiagnostics(clearance, disk, samples, wet_detection, extra_mass, hull_fraction, water)
        version = "still_transition_v1" if water is None else "wave_transition_v1"
    else:
        propeller = bindings.lookup_air(workspace._shaft_rpm)
        terms = (bindings.damping_load(state.body.angular_velocity_B),)
    pulse = model.pulse_load(time_s)

    observation = bindings.observe(state.body, speed)
    integral = state.height_integral_m_s
    control_command = None
    if model.pid is None:
        command = bindings.command(state.duty)
    elif index % model.clock.control_stride == 0:
        if wet:
            table = model.propeller_map.table
            water = wet_detection > 0.5
            pid_options = {
                "buoyancy_N": float(buoyancy.force_W[:, 2].sum()),
                "added_mass_kg": extra_mass,
                "inverse": lambda thrust: table.inverse(thrust, water),
                "max_thrust_N": table.thrust_limit(water),
            }
        control_command, integral = model.pid(
            observation, reference, integral, model.clock.control_period_s, **pid_options,
        )
        command = control_command.duty
    else:
        command = state.duty
    duty = state.duty if command is state.duty else constant_array(command)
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

    view = StepView(time_s, state, reference, points, propeller, observation, duty, electrical, loads, body,
                    control_command is not None, control_command, diagnostics)
    if next_body is None:
        return view, state
    candidate = RunState(next_body, electrical.shaft.omega_next_radps, duty,
                         valid, step=index + 1, previous_bus_V=electrical.bus.bus_V,
                         height_integral_m_s=integral, directions=directions,
                         hull_fraction=hull_fraction, wet_detection=wet_detection, medium=medium)
    return view, candidate

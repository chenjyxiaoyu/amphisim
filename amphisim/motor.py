"""Four motor channels coupled through a shared resistive battery bus."""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import sqrt, tau

import numpy as np
from numpy.typing import ArrayLike, NDArray

from amphisim.core.types import constant_array
from amphisim.vehicle.definition import ShaftLayout

_BUS_TOLERANCE_V = 1e-8


@dataclass(frozen=True, slots=True)
class MotorParams:
    kv_rpm_per_V: float
    winding_resistance_ohm: float
    no_load_current_A: float
    shaft_inertia_kg_m2: float
    esc_gain: float
    current_limit_A: float

    def __post_init__(self) -> None:
        if not np.isfinite((self.kv_rpm_per_V, self.winding_resistance_ohm, self.no_load_current_A,
                            self.shaft_inertia_kg_m2, self.esc_gain, self.current_limit_A)).all():
            raise ValueError("motor parameters must be finite")
        if min(self.kv_rpm_per_V, self.winding_resistance_ohm, self.shaft_inertia_kg_m2,
               self.current_limit_A) <= 0 or self.no_load_current_A < 0 or not 0 < self.esc_gain <= 1:
            raise ValueError("motor requires positive KV, resistance, inertia and current limit, "
                             "nonnegative no-load current and ESC gain in (0, 1]")


@dataclass(frozen=True, slots=True)
class BatteryParams:
    open_circuit_voltage_V: float
    battery_resistance_ohm: float

    def __post_init__(self) -> None:
        values = (self.open_circuit_voltage_V, self.battery_resistance_ohm)
        if not np.isfinite(values).all() or min(values) < 0:
            raise ValueError("battery voltage and internal resistance must be finite and nonnegative")


@dataclass(frozen=True, slots=True, eq=False)
class SharedBus:
    rotor_ids: tuple[str, ...]
    motor_params: tuple[MotorParams, ...]
    battery: BatteryParams
    ke_kt: NDArray[np.float64] = field(init=False)
    winding_resistance_ohm: NDArray[np.float64] = field(init=False)
    no_load_current_A: NDArray[np.float64] = field(init=False)
    shaft_inertia_kg_m2: NDArray[np.float64] = field(init=False)
    esc_gain: NDArray[np.float64] = field(init=False)
    current_limit_A: NDArray[np.float64] = field(init=False)
    equal_shaft_inertia: bool = field(init=False)

    def __post_init__(self) -> None:
        ids = tuple(self.rotor_ids)
        params = tuple(self.motor_params)
        if len(ids) != 4 or len(set(ids)) != 4 or len(params) != 4:
            raise ValueError("shared bus requires four unique rotor IDs and four motors")
        object.__setattr__(self, "rotor_ids", ids)
        object.__setattr__(self, "motor_params", params)
        object.__setattr__(self, "equal_shaft_inertia", len({motor.shaft_inertia_kg_m2 for motor in params}) == 1)
        ke = constant_array([(60 / tau) / motor.kv_rpm_per_V for motor in params])
        if not np.isfinite(ke).all():
            raise ValueError("motor KV produces a nonfinite torque or back-EMF constant")
        object.__setattr__(self, "ke_kt", ke)
        for name in ("winding_resistance_ohm", "no_load_current_A", "shaft_inertia_kg_m2",
                     "esc_gain", "current_limit_A"):
            object.__setattr__(self, name, constant_array([getattr(motor, name) for motor in params]))


@dataclass(frozen=True, slots=True, eq=False)
class BusSolution:
    bus_V: float
    I_raw_A: NDArray[np.float64]
    I_A: NDArray[np.float64]
    effective_duty: NDArray[np.float64]
    pack_A: float
    drive_Nm: NDArray[np.float64]
    current_limited: NDArray[np.bool_]
    esc_loss_W: NDArray[np.float64]
    residual_V: float
    roots_V: tuple[float, ...]
    converged: bool = True


class BusSolveError(RuntimeError):
    def __init__(self, step: int, time_s: float, channel: str, residual_V: float, reason: str):
        self.step = step
        self.time_s = time_s
        self.channel = channel
        self.residual_V = residual_V
        super().__init__(f"{channel} step={step} t={time_s:g}s residual={residual_V:g} V: {reason}")


def _channel_vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
    try:
        raw = np.asarray(values)
        if np.iscomplexobj(raw):
            raise ValueError("complex inputs are unsupported")
        vector = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must contain real numbers") from error
    if vector.shape != (4,):
        raise ValueError(f"{name} must have shape (4,)")
    return vector


def _bisect(
    residual: Callable[[float], float], lo: float, hi: float, f_lo: float, f_hi: float,
) -> float:
    for _ in range(96):
        mid = lo + 0.5 * (hi - lo)
        value = residual(mid)
        if value == 0.0 or hi - lo <= 1e-11 or mid in (lo, hi):
            return min(((lo, f_lo), (mid, value), (hi, f_hi)), key=lambda sample: abs(sample[1]))[0]
        if (value > 0) == (f_lo > 0):
            lo, f_lo = mid, value
        else:
            hi, f_hi = mid, value
    return lo if abs(f_lo) < abs(f_hi) else hi


def _bracket_points(
    voc: float, rb: float, start: NDArray[np.float64], cap: NDArray[np.float64],
    slope: NDArray[np.float64], capped_current_voltage: NDArray[np.float64],
) -> list[float]:
    knots = sorted({0.0, voc, *(float(v) for v in np.r_[start, cap] if 0 < v < voc)})
    points = [knots[0]]
    for lo, hi in zip(knots, knots[1:]):
        mid = lo + 0.5 * (hi - lo)
        # On each interval the residual at a root has the form a*V + c/V + b.
        # Its minimum splits the interval into monotone pieces.
        a = 1 + rb * np.sum(slope[(start <= mid) & (mid < cap)])
        c = rb * np.sum(capped_current_voltage[cap <= mid])
        minimum = np.sqrt(c / a)
        if lo < minimum < hi:
            points.append(float(minimum))
        points.append(hi)
    return points


def _bracketed_roots(
    residual: Callable[[float], float], points: list[float],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Identify exact contacts and bracket sign changes on the monotone intervals."""
    values = [residual(point) for point in points]
    roots: dict[float, bool] = {}
    for i, (point, value) in enumerate(zip(points, values, strict=True)):
        if value == 0.0:
            roots[point] = (i == 0 or values[i - 1] < 0) and (i == len(points) - 1 or values[i + 1] > 0)
    for lo, hi, f_lo, f_hi in zip(points, points[1:], values, values[1:]):
        if (f_lo < 0 < f_hi) or (f_hi < 0 < f_lo):
            root = _bisect(residual, lo, hi, f_lo, f_hi)
            if root > 0 and abs(residual(root)) < _BUS_TOLERANCE_V:
                roots[root] = f_lo < f_hi
    return tuple(sorted(roots)), tuple(sorted(root for root, rising in roots.items() if rising))


def solve_shared_bus(
    duty: ArrayLike, shaft_speed_radps: ArrayLike, motors: SharedBus, *,
    previous_bus_V: float | None = None, step: int = 0, time_s: float = 0.0,
) -> BusSolution:
    """Solve the common voltage and return all four channels at that voltage."""
    command = _channel_vector(duty, "duty")
    speed = _channel_vector(shaft_speed_radps, "shaft_speed_radps")
    invalid = np.flatnonzero(~np.isfinite(command) | ~np.isfinite(speed))
    if invalid.size:
        raise BusSolveError(step, time_s, motors.rotor_ids[invalid[0]], float("inf"),
                            "nonfinite duty or shaft speed")
    if np.any((command < 0) | (command > 1)) or np.any(speed < 0):
        raise ValueError("duty must be in [0, 1] and shaft speed must be nonnegative")
    if previous_bus_V is not None and (not np.isfinite(previous_bus_V) or previous_bus_V < 0):
        raise ValueError("previous_bus_V must be finite and nonnegative")

    voc = motors.battery.open_circuit_voltage_V
    rb = motors.battery.battery_resistance_ohm
    gain = motors.esc_gain
    resistance = motors.winding_resistance_ohm
    limit = motors.current_limit_A
    error_residual = float("inf")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            emf = motors.ke_kt * speed
            command_gain = command * gain

            def evaluate(voltage: float) -> tuple[NDArray, NDArray, NDArray, float, float]:
                raw = (command_gain * voltage - emf) / resistance
                current = np.clip(raw, 0, limit)
                effective = np.minimum(command, (emf + resistance * current) / (gain * voltage)) if voltage else np.zeros(4)
                pack = float(effective @ current)
                target = float(voc - np.multiply(rb, pack))
                return raw, current, effective, pack, target

            if rb and voc:
                conducting = command_gain > 0
                cap = np.divide(emf + resistance * limit, command_gain, out=np.full(4, np.inf), where=conducting)
                # This upper bound on the negative slope also proves uniqueness.
                may_have_many = rb * np.sum((command * limit / cap)[cap <= voc]) >= 1
            else:
                may_have_many = False

            voltage = voc
            for _ in range(16):
                target = evaluate(voltage)[-1]
                error_residual = voltage - target
                if abs(error_residual) < _BUS_TOLERANCE_V and (target > 0 or voc == 0):
                    break
                voltage = 0.5 * voltage + 0.5 * max(0.0, target)
            else:
                error_residual = voltage - evaluate(voltage)[-1]

            if may_have_many or abs(error_residual) >= _BUS_TOLERANCE_V:
                def residual(value: float) -> float:
                    return value - evaluate(value)[-1]

                points = [0.0, voc]
                if may_have_many:
                    start = np.divide(emf, command_gain, out=np.full(4, np.inf), where=conducting)
                    slope = command * command_gain / resistance
                    cap_term = (emf + resistance * limit) * limit / gain
                    points = _bracket_points(voc, rb, start, cap, slope, cap_term)
                roots, stable = _bracketed_roots(residual, points)
                if not roots:
                    raise BusSolveError(step, time_s, "shared_bus", error_residual, "no feasible bracketed voltage")
                voltage = max(stable, default=roots[-1])
                if previous_bus_V is not None and stable:
                    voltage = min(stable, key=lambda root: (abs(root - previous_bus_V), -root))
            else:
                roots = (voltage,)

            raw, current, effective, pack, target = evaluate(voltage)
            # Test the circuit equation before accepting a positive-source solution.
            error_residual = voltage - target
            if (not np.isfinite(error_residual) or abs(error_residual) >= _BUS_TOLERANCE_V
                or (voc > 0 and min(target, voltage) <= 0)):
                raise BusSolveError(step, time_s, "shared_bus", error_residual, "voltage failed convergence check")
            drive = motors.ke_kt * (current - motors.no_load_current_A)
            drive = np.where(speed == 0, np.maximum(0.0, drive), drive)
            esc_loss = (1 - gain) * voltage * effective * current
    except FloatingPointError as error:
        raise BusSolveError(step, time_s, "shared_bus", error_residual, str(error)) from error

    return BusSolution(voltage, raw, current, effective, pack, drive, raw > limit, esc_loss,
                       error_residual, roots)


_SPEED_FLOOR_RADPS = 1e-6


@dataclass(frozen=True, slots=True, eq=False)
class ShaftStep:
    omega_next_radps: NDArray[np.float64]
    Qstep_Nm: NDArray[np.float64]
    reaction_torque_B_Nm: NDArray[np.float64]
    effective_inertia_kg_m2: NDArray[np.float64]
    momentum_rate_Nm: NDArray[np.float64]
    stop_reaction_Nm: NDArray[np.float64]
    residual_Nm: NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class ElectricalStep:
    bus: BusSolution
    shaft: ShaftStep


class ShaftSolveError(RuntimeError):
    def __init__(self, step: int, time_s: float, channel: str, residual_Nm: float, reason: str):
        self.step = step
        self.time_s = time_s
        self.channel = channel
        self.residual_Nm = residual_Nm
        super().__init__(f"{channel} step={step} t={time_s:g}s residual={residual_Nm:g} N·m: {reason}")


def advance_shaft(
    shaft_speed_radps: ArrayLike, drive_Nm: ArrayLike, load_Nm: ArrayLike,
    shaft_inertia_kg_m2: ArrayLike, dt_s: float, layout: ShaftLayout, *,
    film_inertia_kg_m2: ArrayLike | None = None, step: int = 0, time_s: float = 0.0,
    representative: bool = False, equal_shaft_inertia: bool = False,
) -> ShaftStep:
    """Advance with frozen quadratic drag and inertia over one interval, without mutating inputs."""
    speed = _channel_vector(shaft_speed_radps, "shaft_speed_radps")
    drive = _channel_vector(drive_Nm, "drive_Nm")
    load = _channel_vector(load_Nm, "load_Nm")
    dry_inertia = _channel_vector(shaft_inertia_kg_m2, "shaft_inertia_kg_m2")
    film = np.zeros(4) if film_inertia_kg_m2 is None else _channel_vector(film_inertia_kg_m2, "film_inertia_kg_m2")
    if not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("dt_s must be finite and positive")
    invalid = np.flatnonzero(~np.isfinite([speed, drive, load, dry_inertia, film]).all(axis=0))
    if invalid.size:
        raise ShaftSolveError(step, time_s, layout.rotor_ids[invalid[0]], float("inf"), "nonfinite shaft input")
    if np.any(speed < 0) or np.any(load < 0) or np.any(dry_inertia <= 0) or np.any(film < 0):
        raise ValueError("shaft speed, load and film inertia must be nonnegative and dry inertia positive")

    if representative:
        dynamic = (speed, drive, load, film)
        inputs = dynamic if equal_shaft_inertia else (*dynamic, dry_inertia)
        if any(not np.allclose(values, values[0], atol=1e-12, rtol=0) for values in inputs):
            raise ValueError("representative shaft requires four identical loads and shaft inputs")
        speed, drive, load, dry_inertia, film = (values[:1] for values in (speed, drive, load, dry_inertia, film))

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        inertia = dry_inertia + film
        step_per_inertia = dt_s / inertia
        free = speed + step_per_inertia * drive
        positive_free = np.maximum(0.0, free)
        speed_scale = np.maximum(speed, _SPEED_FLOOR_RADPS)
        drag = (load / speed_scale) / speed_scale
        discriminant = 1 + 4 * (step_per_inertia * drag) * positive_free
        next_speed = positive_free / (0.5 + 0.5 * np.sqrt(discriminant))
        ratio = np.divide(next_speed, speed_scale, out=np.zeros_like(speed), where=load > 0)
        Qstep = (load * ratio) * ratio
        momentum_rate = (next_speed - speed) / step_per_inertia
        stop = np.maximum(0.0, -free) / step_per_inertia
        residual = momentum_rate - (drive - Qstep + stop)
        reaction = Qstep + momentum_rate
        # Account for differencing two nearly equal stored speeds at small dt.
        roundoff = 8 * np.finfo(float).eps * (speed + next_speed) / step_per_inertia
        torque_scale = np.maximum(1.0, np.maximum(np.abs(drive), np.maximum(Qstep, stop)))
        # Reject steps whose stored speed cannot resolve a meaningful torque.
        tolerance = 1e-10 * torque_scale + np.minimum(roundoff, 1e-8 * torque_scale)

    finite = np.isfinite([inertia, free, discriminant, residual, reaction, tolerance]).all(axis=0)
    failed = np.flatnonzero(~finite | (np.abs(residual) > tolerance))
    if failed.size:
        index = failed[0]
        error = float(residual[index]) if finite[index] else float("inf")
        raise ShaftSolveError(step, time_s, layout.rotor_ids[index], error, "shaft momentum balance failed")
    if representative:
        next_speed, Qstep, reaction, inertia, momentum_rate, stop, residual = (
            np.repeat(values, 4) for values in (next_speed, Qstep, reaction, inertia, momentum_rate, stop, residual)
        )
    return ShaftStep(next_speed, Qstep, (-layout.spin * reaction)[:, None] * layout.axis_B,
                     inertia, momentum_rate, stop, residual)


def advance(
    duty: ArrayLike, shaft_speed_radps: ArrayLike, load_Nm: ArrayLike, dt_s: float,
    motors: SharedBus, layout: ShaftLayout, *, film_inertia_kg_m2: ArrayLike | None = None,
    previous_bus_V: float | None = None, step: int = 0, time_s: float = 0.0,
    solve_bus: Callable[..., BusSolution] = solve_shared_bus, representative: bool = False,
) -> ElectricalStep:
    """Evaluate the bus at the current speed, then compute a shaft-state candidate."""
    if layout.rotor_ids != motors.rotor_ids:
        raise ValueError("shaft layout and shared bus must use the same rotor order")
    bus = solve_bus(duty, shaft_speed_radps, motors, previous_bus_V=previous_bus_V,
                           step=step, time_s=time_s)
    shaft = advance_shaft(shaft_speed_radps, bus.drive_Nm, load_Nm, motors.shaft_inertia_kg_m2,
                          dt_s, layout, film_inertia_kg_m2=film_inertia_kg_m2, step=step, time_s=time_s,
                          representative=representative, equal_shaft_inertia=motors.equal_shaft_inertia)
    return ElectricalStep(bus, shaft)


@dataclass(frozen=True, slots=True, eq=False)
class LoadedBusCommand:
    duty: NDArray[np.float64]
    bus: BusSolution
    iterations: int


def feedforward_duties_on_loaded_bus(
    shaft_speed_radps: ArrayLike, torque_Nm: ArrayLike, motors: SharedBus, *,
    solve_bus: Callable[..., BusSolution] = solve_shared_bus,
) -> LoadedBusCommand:
    """Find feasible steady commands for the prescribed four speeds and shaft torques."""
    speed = _channel_vector(shaft_speed_radps, "shaft_speed_radps")
    torque = _channel_vector(torque_Nm, "torque_Nm")
    if not np.isfinite([speed, torque]).all() or np.any(speed < 0) or np.any(torque < 0):
        raise ValueError("feedforward speed and torque must be finite and nonnegative")
    with np.errstate(over="ignore"):
        current = torque / motors.ke_kt + motors.no_load_current_A
    over_limit = np.flatnonzero(current > motors.current_limit_A)
    if over_limit.size:
        i = over_limit[0]
        raise ValueError(f"{motors.rotor_ids[i]} needs {current[i]:g} A above the current limit")
    with np.errstate(over="ignore"):
        required_bus_V = (motors.ke_kt * speed + motors.winding_resistance_ohm * current) / motors.esc_gain
    voltage = motors.battery.open_circuit_voltage_V
    for iteration in range(1, 21):
        if voltage <= 0:
            raise ValueError("loaded bus has no positive supply voltage")
        over_duty = np.flatnonzero(required_bus_V > voltage)
        if over_duty.size:
            i = over_duty[0]
            raise ValueError(f"{motors.rotor_ids[i]} needs duty above 1 at bus voltage {voltage:g} V")
        duty = required_bus_V / voltage
        bus = solve_bus(duty, speed, motors, previous_bus_V=voltage)
        if (not bus.converged or not np.isfinite([bus.bus_V, bus.residual_V]).all()
            or bus.bus_V <= 0 or abs(bus.residual_V) >= _BUS_TOLERANCE_V):
            raise ValueError(f"shared_bus returned an invalid trim voltage, residual {bus.residual_V:g} V")
        if not np.isfinite(bus.I_A).all() or np.any(bus.I_A > motors.current_limit_A):
            raise ValueError("shared_bus returned invalid or over-limit current during trim")
        voltage_tolerance = 1e-9 if iteration < 20 else _BUS_TOLERANCE_V
        if abs(bus.bus_V - voltage) < voltage_tolerance:
            if np.any(required_bus_V > bus.bus_V + voltage_tolerance):
                raise ValueError("target requires duty above 1 at the final loaded bus voltage")
            return LoadedBusCommand(duty, bus, iteration)
        voltage = bus.bus_V
        if iteration == 19:
            # At the requested current, deff=d and pack power is fixed. The higher
            # root provides a final seed when the fixed-point update is too slow.
            voc = motors.battery.open_circuit_voltage_V
            power = float(required_bus_V @ current)
            discriminant = 1 - 4 * (motors.battery.battery_resistance_ohm / voc) * (power / voc)
            if not np.isfinite(discriminant) or discriminant < 0:
                raise ValueError("battery has no real high-voltage equilibrium for the requested load")
            voltage = 0.5 * voc * (1 + sqrt(discriminant))
    raise ValueError(f"loaded-bus feedforward did not settle in 20 iterations (last voltage {voltage:g} V)")

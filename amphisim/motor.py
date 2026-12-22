"""Four motor channels coupled through a shared resistive battery bus."""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import tau

import numpy as np
from numpy.typing import ArrayLike, NDArray

from amphisim.core.types import constant_array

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

    def __post_init__(self) -> None:
        ids = tuple(self.rotor_ids)
        params = tuple(self.motor_params)
        if len(ids) != 4 or len(set(ids)) != 4 or len(params) != 4:
            raise ValueError("shared bus requires four unique rotor IDs and four motors")
        object.__setattr__(self, "rotor_ids", ids)
        object.__setattr__(self, "motor_params", params)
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

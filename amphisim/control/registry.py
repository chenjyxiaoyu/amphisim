"""Static research controller declarations and independent hold example."""

from dataclasses import dataclass
from math import isfinite
import json
from types import MappingProxyType
from typing import Callable, Protocol

from amphisim.core.control_port import ControlFrame, ControlStatus, Decision, duty_vector
from .policies import (LoadAwarePolicy, LoadAwareState, PIDPolicy, PIDState,
                       decode_load_aware, decode_pid, encode_state, load_aware_status, pid_status)


class Controller(Protocol):
    def initial_state(self, initial_duty, start_s: float) -> object: ...
    def compute(self, frame: ControlFrame, state: object) -> Decision: ...


class HoldExample:
    __slots__ = ()

    def initial_state(self, initial_duty, start_s):
        return 0

    def compute(self, frame, state):
        return Decision(frame.held_duty, counter(state) + 1)


def empty_parameters(parameters):
    if parameters != {}:
        raise ValueError("controller uses scenario gains and requires an empty controller_params object")


def counter(value):
    if type(value) is not int or value < 0:
        raise ValueError("hold_example state must be a nonnegative integer")
    return value


@dataclass(frozen=True, slots=True)
class Registration:
    version: int
    state_version: int
    state_type: type
    validate_parameters: Callable
    factory: Callable
    encode: Callable
    decode: Callable
    shaft_deadline_s: float | None = None
    status: Callable = lambda state: ControlStatus()


LEGACY_MODES = frozenset({"pid", "load_aware"})
RESEARCH_CONTROLLERS = MappingProxyType({
    "hold_example": Registration(1, 1, int, empty_parameters, lambda setup, params: HoldExample(),
                                 counter, counter),
    "pid": Registration(1, 1, PIDState, empty_parameters,
                        lambda setup, params: PIDPolicy(**setup.pid_arguments()), encode_state, decode_pid, status=pid_status),
    "load_aware": Registration(1, 1, LoadAwareState, empty_parameters,
                               lambda setup, params: LoadAwarePolicy(**setup.load_aware_arguments()),
                               encode_state, decode_load_aware, .008, load_aware_status),
})


def research_registration(mode, version, parameters):
    registration = RESEARCH_CONTROLLERS.get(mode)
    if registration is None:
        raise ValueError(f"unknown research control_mode {mode!r}")
    if version is not None and (type(version) is not int or version != registration.version):
        raise ValueError(f"unsupported controller_version for {mode!r}")
    registration.validate_parameters(parameters)
    return registration


@dataclass(frozen=True, slots=True)
class BoundController:
    mode: str
    nominal: object
    registration: Registration
    algorithm: Controller
    _tuning_json: str = "{}"
    _parameters_json: str = "{}"

    def tuning_snapshot(self) -> dict:
        return json.loads(self._tuning_json)

    def parameters_snapshot(self) -> dict:
        return json.loads(self._parameters_json)

    def _validate_state_type(self, state):
        if type(state) is not self.registration.state_type:
            raise ValueError("unexpected controller state type")

    def initial_state(self, initial_duty, start_s):
        if not isfinite(start_s) or start_s < 0:
            raise ValueError("invalid controller start time")
        candidate = self.algorithm.initial_state(duty_vector(initial_duty), start_s)
        self._validate_state_type(candidate)
        return candidate

    def compute(self, frame: ControlFrame, state: object) -> Decision:
        if type(frame) is not ControlFrame:
            raise ValueError("controller requires a restricted ControlFrame")
        self._validate_state_type(state)
        decision = self.algorithm.compute(frame, state)
        if type(decision) is not Decision:
            raise ValueError("controller must return a Decision")
        self._validate_state_type(decision.next_state)
        return decision

    def status(self, state) -> ControlStatus:
        self._validate_state_type(state)
        return self.registration.status(state)

    def encode_state(self, state):
        self._validate_state_type(state)
        return {"control_mode": self.mode, "controller_version": self.registration.version,
                "state_version": self.registration.state_version, "state": self.registration.encode(state)}

    def decode_state(self, payload):
        if not isinstance(payload, dict) or set(payload) != {
            "control_mode", "controller_version", "state_version", "state"
        } or payload["control_mode"] != self.mode or any(
            type(payload[key]) is not int or payload[key] != expected
            for key, expected in (("controller_version", self.registration.version),
                                  ("state_version", self.registration.state_version))
        ):
            raise ValueError("incompatible controller state envelope")
        try:
            state = self.registration.decode(payload["state"])
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError("malformed controller state") from error
        self._validate_state_type(state)
        return state

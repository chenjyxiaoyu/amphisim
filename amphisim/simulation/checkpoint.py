"""Versioned, portable snapshots of the next sample to evaluate."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from amphisim.core.types import BodyState
from amphisim.propeller.transition import DirectionState
from amphisim.simulation.state import RunState


@dataclass(frozen=True, slots=True)
class Checkpoint:
    model_digest: str
    state: RunState

    def snapshot(self) -> dict:
        from amphisim.results.six_dof import json_ready

        return {"schema_version": 1, "model_digest": self.model_digest, "state": json_ready(asdict(self.state))}


def load_checkpoint(path: str | Path) -> Checkpoint:
    """Read a JSON restart without evaluating any model or loading executable objects."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["schema_version"] != 1:
            raise ValueError("unsupported checkpoint version")
        state = data["state"]
        state["body"] = BodyState(**state["body"])
        state["directions"] = tuple(DirectionState(
            **{**item, "samples": tuple(map(tuple, item["samples"])),
               "deep_samples": tuple(map(tuple, item["deep_samples"]))},
        ) for item in state["directions"])
        checkpoint = Checkpoint(data["model_digest"], RunState(**state))
        return checkpoint
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid checkpoint: {error}") from error


def restore(model, checkpoint: Checkpoint) -> RunState:
    """Require full model identity and valid committed clock and wet state."""
    if model.wet_step is None or model.model_digest is None or checkpoint.model_digest != model.model_digest:
        raise ValueError("checkpoint model digest does not match the prepared static-water model")
    state = checkpoint.state
    detection = state.wet_detection
    if (state.step > model.clock.intervals or len(state.directions) != 4
        or detection is None or detection.shape != (4,) or not np.all((0 <= detection) & (detection <= 1))
        or state.shaft_speed_radps.shape != (4,) or not np.all(np.isfinite(state.shaft_speed_radps))
        or np.any(state.shaft_speed_radps < 0) or state.duty.shape != (4,)
        or not np.all((0 <= state.duty) & (state.duty <= 1))
        or state.previous_bus_V is None or not np.isfinite(state.previous_bus_V) or state.previous_bus_V < 0
        or not np.isfinite(state.height_integral_m_s)):
        raise ValueError("invalid committed checkpoint state")
    previous_time = model.clock.time_s(state.step - 1) if state.step else None
    for direction in state.directions:
        if ((direction.samples[-1][0] if direction.samples else None) != previous_time
            or direction.direction not in {"undecided", "entering", "exiting"}
            or direction.pending not in {"undecided", "entering", "exiting"}):
            raise ValueError("checkpoint direction samples do not match the committed clock")
    if (state.hull_fraction is None) != (state.step == 0) or (
        state.hull_fraction is not None and not 0 <= state.hull_fraction <= 1
    ):
        raise ValueError("checkpoint hull state does not match the committed clock")
    return state

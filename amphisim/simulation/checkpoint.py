"""Versioned, portable snapshots of the next sample to evaluate."""

from dataclasses import dataclass

import numpy as np

from amphisim.simulation.state import RunState


@dataclass(frozen=True, slots=True)
class Checkpoint:
    model_digest: str
    state: RunState

def restore(model, checkpoint: Checkpoint) -> RunState:
    """Require full model identity and valid committed clock and wet state."""
    if model.wet_step is None or model.model_digest is None or checkpoint.model_digest != model.model_digest:
        raise ValueError("checkpoint model digest does not match the prepared crossing model")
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
    water, medium = model.wet_step.water, state.medium
    if (water is None) != (medium is None):
        raise ValueError("checkpoint medium state does not match the prepared model")
    if medium is not None:
        for value in (medium.wake_depth, medium.wake_target, medium.vortex_depth, medium.vortex_target):
            if value is None or value.shape != (4,) or not np.isfinite(value).all() or np.any(value < 0):
                raise ValueError("invalid checkpoint depression state")
        sections = len(model.geometry.section_ids)
        for value, shape, maximum in (
            (medium.weights, (4, 2), 1), (medium.fractions, (sections,), 1),
            (medium.carried, (sections,), np.inf), (medium.film_wetness, (4,), 1),
        ):
            if ((value is None) != (state.step == 0) or (value is not None and (
                value.shape != shape or not np.isfinite(value).all() or np.any((value < 0) | (value > maximum))
            ))):
                raise ValueError("invalid checkpoint water or film memory")
        local = medium.section_clearance
        if (local is None and water.background_rate and state.step
            or local is not None and (local.shape != (sections,) or not np.isfinite(local).all())):
            raise ValueError("invalid checkpoint section clearance")
        frame, grid = medium.frame, water.grid
        if (frame is None) != (grid is None):
            raise ValueError("checkpoint wake frame does not match model")
        if frame is not None:
            stride = model.clock.wake_stride
            if (type(frame.step) is not int or frame.step != state.step // stride * stride
                or frame.center_m.shape != (2,) or frame.eta_m.shape != grid.damping.shape
                or frame.rate_mps.shape != frame.eta_m.shape or frame.pending_head_m.shape != (4,)
                or not all(np.isfinite(x).all() for x in (frame.center_m, frame.eta_m, frame.rate_mps, frame.pending_head_m))
                or np.any(frame.pending_head_m < 0) or (frame.step == state.step and np.any(frame.pending_head_m))):
                raise ValueError("invalid checkpoint wake clock or frame arrays")
    return state

"""Data exchanged with the selected contact model. No model imports here."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True, slots=True)
class ContactSample:
    rpm: np.ndarray
    hub: np.ndarray
    reference_rpm: np.ndarray
    regime: np.ndarray
    exit_height: np.ndarray
    dt_s: float
    gravity: float
    previous: np.ndarray | None
    memory_scale: float
    coupled: bool
    disk_clearance: np.ndarray | None
    grid: object
    wet_fraction: np.ndarray | None
    diagnostic: object
    direction: object
    directional_memory: object
    load_target: np.ndarray | None


@dataclass(frozen=True, slots=True)
class ContactWeights:
    target: np.ndarray
    used: np.ndarray
    next_weight: np.ndarray
    fr: np.ndarray
    outside: np.ndarray
    entry_outside: np.ndarray
    ventilation: np.ndarray | None = None


class ContactModel(Protocol):
    def weights(self, sample: ContactSample, propeller, curve, strategy, ventilation) -> ContactWeights: ...
    def trim_weights(self, propeller, h, crossing, ventilation, gravity, grid) -> np.ndarray: ...

"""Explicit privileged input adapter for historical PID parity checks."""

from dataclasses import dataclass

import numpy as np

from .policies import PIDPolicy, pid_command


@dataclass(frozen=True, slots=True)
class HistoricalPID:
    policy: PIDPolicy

    def evaluate(self, observation, reference, integral, period, *,
                 filtered_switch, buoyancy_N, added_mass_kg):
        return pid_command(self.policy.law, observation, reference, integral, period,
                           np.asarray(filtered_switch) > .5, self.policy.inverse,
                           self.policy.maximum, (buoyancy_N, added_mass_kg))

"""Explicit privileged input adapter for historical PID parity checks."""

from dataclasses import dataclass

import numpy as np

from .policies import PIDPolicy, PIDState, PolicyEvaluation, pid_command


@dataclass(frozen=True, slots=True)
class HistoricalPID:
    policy: PIDPolicy

    def evaluate(self, observation, reference, integral, period, *,
                 filtered_switch, buoyancy_N, added_mass_kg):
        detection = tuple(map(float, filtered_switch))
        wet = np.asarray(detection) > .5
        if self.policy.inverse is None:
            wet[:] = False
        command, following = pid_command(
            self.policy.law.compute, observation, reference, integral, period, wet,
            self.policy.inverse, self.policy.maximum, (buoyancy_N, added_mass_kg),
        )
        return PolicyEvaluation(command, PIDState(following, detection),
                                np.repeat(wet[:, None], 2, axis=1).astype(float))

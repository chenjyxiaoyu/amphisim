"""Fixed sampling grids for replay. Dynamic wake corrections stay in Replay."""

import numpy as np

PLAY_POINTS = 21
DETAIL_POINTS = 41
WAVE_POINTS = 101


def spatial_terms(wave, xy, times):
    """Use the original sampler if regrouping phases risks losing 1e-10 m accuracy."""
    # Bound argument roundoff over the entire view and time interval, including
    # cancellation in phase - x·k. Allow for the two weighted reductions too.
    radius = np.max(np.abs(xy), axis=(0, 1))
    magnitude = (np.abs(wave.phase_rad) + np.abs(wave.wavevector_radpm) @ radius
                 + wave.omega_radps * max(abs(times[0]), abs(times[-1])))
    estimate = 16 * np.finfo(float).eps * (wave.amplitude_m @ (magnitude + len(magnitude)))
    if not estimate <= 1e-10:
        return None
    phase = wave.phase_rad - xy @ wave.wavevector_radpm.T
    return wave.amplitude_m * np.sin(phase), wave.amplitude_m * np.cos(phase)

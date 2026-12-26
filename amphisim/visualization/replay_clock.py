"""Wall-clock playback independent of rendering and GUI timer precision."""

from math import ceil, floor, isfinite
from time import monotonic

DEFAULT_TARGET_FPS = 60


def validate_target_fps(value):
    if type(value) is not int or not 1 <= value <= 120:
        raise ValueError("target_fps: expected an integer from 1 to 120")
    return value


class ReplayClock:
    def __init__(self, start, end, speed, target_fps=DEFAULT_TARGET_FPS, *, now=monotonic):
        self.start, self.end = float(start), float(end)
        self.period = 1. / validate_target_fps(target_fps)
        self.now = now
        self.playing = False
        self.missed = 0
        self.seek(self.start)
        self.set_speed(speed)

    def _at(self, wall):
        if not self.playing:
            return self.time_anchor
        return min(self.end, self.time_anchor + (wall - self.wall_anchor) * self.speed)

    def target(self):
        return self._at(self.now())

    def set_speed(self, speed):
        if not isfinite(speed) or speed <= 0:
            raise ValueError("speed must be positive")
        wall = self.now()
        self.time_anchor = self._at(wall)
        self.wall_anchor = wall
        self.speed = speed

    def seek(self, time_s):
        self.time_anchor = max(self.start, min(self.end, time_s))
        self.wall_anchor = self.now()
        self.deadline = self.wall_anchor + self.period
        if self.time_anchor == self.end:
            self.playing = False

    def play(self):
        if not self.playing and self.start < self.end:
            self.seek(self.start if self.time_anchor == self.end else self.time_anchor)
            self.playing = True

    def pause(self, displayed):
        self.playing = False
        self.seek(displayed)

    def delay_ms(self):
        """Reserve one wakeup after submission. Skip elapsed beats in O(1)."""
        wall = self.now()
        remaining = self.deadline - wall
        if remaining <= 0:
            elapsed = 1 + floor(-remaining / self.period)
            self.missed += elapsed - 1  # Serve the latest beat immediately.
            self.deadline += elapsed * self.period
            return 1
        self.deadline += self.period
        until_end = (self.end - self._at(wall)) / self.speed
        return max(1, ceil(1000 * min(remaining, until_end)))

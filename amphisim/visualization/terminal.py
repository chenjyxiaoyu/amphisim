"""Transient progress and the two-line summary for single-run terminals."""

from collections import deque
from math import ceil
from os import get_terminal_size
from time import monotonic


def format_summary(summary):
    return f"Run    | {summary['status'].upper()}\nOutput | {summary.get('output_dir') or '-'}"


class TerminalProgress:
    def __init__(self, stream, *, clock=monotonic):
        self._stream = stream
        self._clock = clock
        self._samples = deque()
        self._width = 0

    def advance(self, done, total):
        if self._stream is None:
            return
        now = self._clock()
        samples = self._samples
        complete = done == total
        if samples and not complete and now < samples[-1][0] + 0.2:
            return
        samples.append((now, done))
        while len(samples) > 1 and samples[0][0] < now - 5.0:
            samples.popleft()
        elapsed = now - samples[0][0]
        advanced = done - samples[0][1]
        eta = ""
        if not complete:
            eta = "ETA --:--"
            if elapsed >= 1.0 and advanced > 0:
                seconds = ceil((total - done) * elapsed / advanced)
                hours, remainder = divmod(seconds, 3600)
                minutes, seconds = divmod(remainder, 60)
                duration = f"{minutes:02d}:{seconds:02d}"
                eta = f"ETA {hours:02d}:{duration}" if hours else f"ETA {duration}"

        percent = f"{100 * done // total}%"
        counts = f"{done}/{total}"
        suffix = "  ".join(part for part in (percent, counts, eta) if part)
        columns = self._columns() - 1
        if len(suffix) > columns:
            suffix = "  ".join(part for part in (percent, eta) if part).lstrip()
        size = min(20, columns - len(suffix) - 4)
        if size >= 1:
            filled = size * done // total
            suffix = f"[{'#' * filled}{'-' * (size - filled)}]  {suffix}"
        self._replace(suffix[:max(0, columns)])

    def saving(self):
        self._replace("Saving results..."[:max(1, self._columns() - 1)])

    def clear(self):
        if self._width:
            self._replace("")

    def _columns(self):
        if self._stream is not None:
            try:
                return get_terminal_size(self._stream.fileno()).columns or 80
            except (OSError, AttributeError, ValueError):
                pass
        return 80

    def _replace(self, line):
        if self._stream is None:
            return
        padding = " " * max(0, self._width - len(line))
        tail = "\r" if padding else ""
        try:
            self._stream.write(f"\r{line}{padding}{tail}")
            self._stream.flush()
        except (OSError, ValueError):
            self._stream = None
        self._width = len(line)

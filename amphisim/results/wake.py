"""Disk-backed recording of the committed wake frames used by the history."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


from amphisim.results.schema import WAKE_FIELDS


class WakeRecorder:
    def __init__(self, directory: Path, *, first_step, last_step, stride, shape, dt_s, dx_m):
        self.directory = directory
        self.stride = stride
        self.first_frame = first_step // stride
        self.count = last_step // stride - self.first_frame + 1
        self.dt_s, self.dx_m = dt_s, dx_m
        self.offset = (np.asarray(shape[::-1]) - 1) * dx_m / 2
        self.heights = np.lib.format.open_memmap(directory / "height_m.npy", "w+", dtype=float,
                                                shape=(self.count, *shape))
        self.rates = np.lib.format.open_memmap(directory / "rate_mps.npy", "w+", dtype=float,
                                              shape=(self.count, *shape))
        self.origin = np.zeros((self.count, 2))
        self.present = np.zeros(self.count, dtype=bool)

    def write(self, frame_step, center, height, rate):
        index = frame_step // self.stride - self.first_frame
        if not 0 <= index < self.count or frame_step % self.stride:
            raise ValueError("wake frame is outside its recording clock")
        if self.present[index]:
            return
        self.origin[index] = center - self.offset
        if np.any(height):
            self.heights[index] = height
        if np.any(rate):
            self.rates[index] = rate
        self.present[index] = True

    def describe(self, sample_count):
        shapes = {
            "height_m": self.heights.shape, "rate_mps": self.rates.shape,
            "lower_xy_m": self.origin.shape, "time_s": (self.count,),
            "dx_m": (), "sample_frame": (sample_count,),
        }
        return {"file": "wake_grid.npz", "frames": self.count, "dx_m": self.dx_m, "fields": {
            name: {"dtype": dtype, "unit": unit, "source": source, "shape": list(shapes[name])}
            for name, (dtype, unit, source) in WAKE_FIELDS.items()
        }}

    def finish(self, history):
        frame_step = (np.arange(self.count) + self.first_frame) * self.stride
        sample_frame = history["wake_frame_step"] // self.stride - self.first_frame
        if not self.present.all() or not np.array_equal(frame_step[sample_frame], history["wake_frame_step"]):
            raise ValueError("wake frames do not cover the recorded history")
        self.heights.flush()
        self.rates.flush()
        for key, value in (("lower_xy_m", self.origin), ("time_s", frame_step * self.dt_s),
                           ("dx_m", self.dx_m), ("sample_frame", sample_frame)):
            np.save(self.directory / (key + ".npy"), value, allow_pickle=False)
        output = self.directory / "wake_grid.npz"
        with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for path in sorted(self.directory.glob("*.npy")):
                archive.write(path, path.name)
        return output

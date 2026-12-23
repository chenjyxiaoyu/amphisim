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
        self.frame_shape = tuple(shape)
        self.shape = (self.count, *self.frame_shape)
        self.frame_bytes = int(np.prod(shape)) * np.dtype(float).itemsize
        self.height_path = directory / "height_m.npy"
        self.rate_path = directory / "rate_mps.npy"
        self._data_offset = self._allocate(self.height_path)
        self._allocate(self.rate_path)
        self.origin = np.zeros((self.count, 2))
        self.present = np.zeros(self.count, dtype=bool)

    def _allocate(self, path):
        with path.open("xb") as stream:
            np.lib.format.write_array_header_1_0(
                stream, {"descr": np.dtype(float).str, "fortran_order": False, "shape": self.shape},
            )
            offset = stream.tell()
            stream.truncate(offset + self.count * self.frame_bytes)
        return offset

    def _write_frame(self, path, index, values):
        if np.any(values):
            frame = np.ascontiguousarray(np.broadcast_to(values, self.frame_shape), dtype=float)
            offset = self._data_offset + index * self.frame_bytes
            with path.open("r+b") as stream:
                stream.seek(offset)
                stream.write(memoryview(frame).cast("B"))

    def write(self, frame_step, center, height, rate):
        index = frame_step // self.stride - self.first_frame
        if not 0 <= index < self.count or frame_step % self.stride:
            raise ValueError("wake frame is outside its recording clock")
        if self.present[index]:
            return
        self.origin[index] = center - self.offset
        self._write_frame(self.height_path, index, height)
        self._write_frame(self.rate_path, index, rate)
        self.present[index] = True

    def describe(self, sample_count):
        shapes = {
            "height_m": self.shape, "rate_mps": self.shape,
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
        for key, value in (("lower_xy_m", self.origin), ("time_s", frame_step * self.dt_s),
                           ("dx_m", self.dx_m), ("sample_frame", sample_frame)):
            np.save(self.directory / (key + ".npy"), value, allow_pickle=False)
        output = self.directory / "wake_grid.npz"
        with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for path in sorted(self.directory.glob("*.npy")):
                archive.write(path, path.name)
        return output

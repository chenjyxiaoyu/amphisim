"""Preallocated history with a sequential, validated sample boundary."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from amphisim.results.schema import FIELDS, WET_FIELDS


@dataclass(frozen=True, slots=True, eq=False)
class History:
    arrays: Mapping[str, np.ndarray]
    term_ids: tuple[str, ...]
    planned_samples: int
    planned_bytes: int | None

    @property
    def sample_count(self) -> int:
        return len(self.arrays["t"])

    def describe(self) -> dict:
        """Describe the actual arrays and the planned sample count."""
        return {
            "samples": self.sample_count,
            "planned_samples": self.planned_samples,
            "planned_bytes": self.planned_bytes,
            "term_ids": list(self.term_ids),
            "fields": {
                name: {"unit": field.unit, "source": field.source, "axis": field.axis,
                       "shape": list(self.arrays[name].shape), "dtype": field.dtype}
                for name, field in (WET_FIELDS if "regime" in self.arrays else FIELDS).items()
            },
        }

    def __getitem__(self, field: str) -> np.ndarray:
        return self.arrays[field]


class Recorder:
    """Copy numeric rows in order. A rejected row never advances the write cursor."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("recorder capacity must be positive")
        self._capacity = capacity
        self._written = 0
        self._term_ids: tuple[str, ...] = ()
        self._arrays: dict[str, np.ndarray] = {}
        self._shapes: dict[str, tuple[int, ...]] = {}
        self._planned_bytes: int | None = None
        self._closed = False

    def write(self, index: int, row: Mapping[str, ArrayLike], term_ids: tuple[str, ...]) -> None:
        if self._closed or index != self._written or index >= self._capacity:
            raise ValueError(f"unexpected history index {index}")
        fields = WET_FIELDS if "regime" in (self._arrays or row) else FIELDS
        if self._written:
            if term_ids != self._term_ids:
                raise ValueError("load term IDs must be stable across history")
            shapes = self._shapes
        else:
            if len(set(term_ids)) != len(term_ids):
                raise ValueError("load term IDs must be unique")
            shapes = {name: field.sample_shape(len(term_ids)) for name, field in fields.items()}
        if row.keys() != fields.keys():
            raise ValueError("sample fields do not match history schema")

        values = {}
        for name, field in fields.items():
            raw = np.asarray(row[name])
            if (raw.shape != shapes[name]
                or raw.dtype.kind not in ("b" if field.dtype == "bool" else "fiu")):
                raise ValueError(f"invalid sample shape or type for {name}")
            value = raw.astype(field.dtype, copy=False)
            if not np.isfinite(value).all():
                raise ValueError(f"nonfinite sample field {name}")
            values[name] = value
        if index and values["t"] <= self._arrays["t"][index - 1]:
            raise ValueError("history time must strictly increase")

        if not self._arrays:
            self._planned_bytes = self._capacity * sum(value.nbytes for value in values.values())
            self._shapes = shapes
            self._arrays = {
                name: np.empty((self._capacity, *value.shape), dtype=value.dtype)
                for name, value in values.items()
            }
            self._term_ids = term_ids
        for name, value in values.items():
            self._arrays[name][index] = value
        self._written += 1

    def finish(self, count: int) -> History:
        """Close the recorder and transfer the complete buffers or compact a partial prefix."""
        if self._closed or not 0 <= count <= self._written:
            raise ValueError("history prefix exceeds the number of written samples")
        if not count:
            arrays = {
                name: np.empty((0, *field.sample_shape(0)), dtype=field.dtype)
                for name, field in FIELDS.items()
            }
        elif count == self._capacity:
            arrays = self._arrays
        else:
            arrays = {name: values[:count].copy() for name, values in self._arrays.items()}
        self._arrays = {}
        self._closed = True
        frozen = {name: np.asarray(memoryview(values).toreadonly()) for name, values in arrays.items()}
        return History(MappingProxyType(frozen), self._term_ids if count else (), self._capacity,
                       self._planned_bytes)

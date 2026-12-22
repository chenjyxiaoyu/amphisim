"""Exclusive output reservation and atomic publication of a hover core archive."""

from collections.abc import Callable, Mapping
import csv
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from amphisim.results.reader import read_history

MARKER = ".incomplete"


class ArchiveCancelled(RuntimeError):
    """Cancellation arrived before archive publication."""


def reserve_output_dir(explicit: str | None, default: Path) -> Path:
    """Claim an empty explicit directory or choose a new default run directory."""
    cwd = Path.cwd().resolve()
    if explicit is not None:
        if not explicit.strip():
            raise ValueError("output directory must not be empty")
        requested = Path(explicit).expanduser()
        directory = requested.resolve()
        if directory == cwd or requested.is_symlink():
            raise ValueError("output directory must not be the working directory or a symbolic link")
        directory.mkdir(parents=True, exist_ok=True)
        if next(directory.iterdir(), None) is not None:
            raise ValueError("output directory must be empty")
    else:
        directory = default.resolve()
        if not directory.is_relative_to(cwd / "runs"):
            raise ValueError("default output directory escapes runs")
        directory.parent.mkdir(parents=True, exist_ok=True)
        try:
            directory.mkdir()
        except FileExistsError:
            if not directory.is_dir():
                raise ValueError("default output path exists as a file")
            number = 1
            while True:
                candidate = directory / f"run_{number:03d}"
                try:
                    candidate.mkdir()
                except FileExistsError:
                    number += 1
                else:
                    directory = candidate
                    break
    with (directory / MARKER).open("x", encoding="utf-8") as marker:
        marker.write("run in progress\n")
    return directory


def json_ready(value):
    """Convert runtime diagnostics to strict JSON values."""
    if isinstance(value, Mapping):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


def _json(path: Path, data) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(json_ready(data), stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def write_incomplete(directory: Path, config: dict, assessment: dict, *,
                     diagnostics: Mapping[str, dict] | None = None) -> None:
    """Record a failed or cancelled attempt and leave its completion marker in place."""
    with TemporaryDirectory(dir=directory) as tmp:
        staging = Path(tmp)
        files = {"config.json": config, "assessment.json": assessment, **(diagnostics or {})}
        for name, data in files.items():
            _json(staging / name, data)
            try:
                os.link(staging / name, directory / name)
            except FileExistsError:
                # A publication failure may have already linked some files.
                if not (staging / "failure.json").exists():
                    _json(staging / "failure.json", {"config": config, "assessment": assessment})
                    os.link(staging / "failure.json", directory / "failure.json")


def write_archive(
    directory: Path, config: dict, history: Mapping[str, np.ndarray], assessment: dict, *,
    cancelled: Callable[[], bool], render: Callable | None = None,
    diagnostics: Mapping[str, dict] | None = None, wake_archive: Path | None = None,
) -> None:
    """Stage and validate data, then link each file without replacing an existing path."""
    if config["status"] != "complete" or not (directory / MARKER).is_file():
        raise ValueError("archive publication requires a completed run and reserved directory")
    with TemporaryDirectory(dir=directory) as tmp:
        staging = Path(tmp)
        _json(staging / "config.json", config)
        _json(staging / "assessment.json", assessment)
        for name, data in (diagnostics or {}).items():
            _json(staging / name, data)
        np.savez(staging / "history.npz", **history, step_t=history["t"][:-1])
        read_history(staging / "history.npz", json.loads((staging / "config.json").read_text(encoding="utf-8")))
        if wake_archive is not None:
            os.link(wake_archive, staging / "wake_grid.npz")
        with (staging / "metrics.csv").open("x", encoding="utf-8", newline="") as stream:
            output = csv.writer(stream)
            output.writerow(("metric", "unit", "value", "channel"))
            for name, value in assessment["metrics"].items():
                if isinstance(value, dict):
                    continue
                channel = ("rotors" if name == "peak_current_A" else
                           "bus" if name == "peak_bus_residual_V" else "body")
                output.writerow((name, "1" if name.endswith("_fraction") else name.rsplit("_", 1)[-1], value, channel))
        if render is not None:
            render(staging, history, config)
        if cancelled():
            raise ArchiveCancelled("cancelled before publication")
        linked = []
        try:
            for file in sorted(staging.iterdir()):
                target = directory / file.name
                os.link(file, target)
                linked.append((file, target))
            if cancelled():
                raise ArchiveCancelled("cancelled before marking archive complete")
            (directory / MARKER).unlink()
        except Exception:
            for source, target in reversed(linked):
                if target.exists() and source.samefile(target):
                    target.unlink()
            raise

"""Command-line entry point for a single simulation run."""

import argparse
import json
from pathlib import Path
import signal
import sys
from threading import Event

from amphisim.results.six_dof import json_ready
from amphisim.simulation.checkpoint import checkpoint_snapshot, load_checkpoint
from amphisim.simulation.job import execute as run_job
from amphisim.visualization.plots import render_hover


def execute(options, *, resource_root, cancelled, progress=None):
    return run_job(options, resource_root=resource_root, cancelled=cancelled, progress=progress, render=render_hover)


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def load_run(options):
    path = options.config.resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("simulation config must be an object")
    data.pop("_说明", None)
    for field in ("scenario", "output_root"):
        if not isinstance(data.get(field), str) or not data[field].strip():
            raise ValueError(f"{field}: expected nonempty string")
    options.scenario = data.pop("scenario")
    options.output_root = path.parent / Path(data.pop("output_root")).expanduser()
    options.water_surface = data.pop("water_surface", {})
    if not isinstance(options.water_surface, dict):
        raise ValueError("water_surface: expected object")
    options.overrides = data


def main(argv=None) -> int:
    parser = _ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Simulation JSON (defaults to ./simulation.json when invoked without arguments)")
    parser.add_argument("--scenario")
    parser.add_argument("--dt", type=float)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--initial-yaw-deg", type=float)
    parser.add_argument("--config-overrides")
    parser.add_argument("--output-dir")
    parser.add_argument("--resume", type=Path)
    try:
        tokens = sys.argv[1:] if argv is None else argv
        options = parser.parse_args(tokens or ["--config", "simulation.json"])
        if options.config is not None:
            if any(v is not None for k, v in vars(options).items() if k != "config"):
                raise ValueError("--config cannot be combined with other options")
            load_run(options)
        elif options.scenario is None:
            options.scenario = "hover"
    except (ValueError, OSError) as error:
        print(json.dumps({"scenario": None, "case": None, "output_dir": None, "passed": False,
                          "checks": {}, "crossings": {}, "status": "parameter_error", "error": str(error)}))
        return 2

    stop = Event()
    signals = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in signals}
    try:
        code, summary = execute(options, resource_root=Path(__file__).resolve().parents[1], cancelled=stop.is_set)
        print(json.dumps(json_ready(summary), ensure_ascii=False, allow_nan=False))
        return code
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())

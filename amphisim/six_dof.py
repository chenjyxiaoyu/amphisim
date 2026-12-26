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
from amphisim.visualization.terminal import TerminalProgress, format_summary


def execute(options, *, resource_root, cancelled, progress=None, saving=None):
    return run_job(options, resource_root=resource_root, cancelled=cancelled, progress=progress,
                   saving=saving, render=render_hover, capture_unexpected=True)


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
    tokens = sys.argv[1:] if argv is None else argv
    display = argparse.Namespace(format=None)
    display_parser = _ArgumentParser(add_help=False)
    display_parser.add_argument("--format", choices=("table", "json"),
                                help="Output format (default: table on a terminal, JSON when redirected)")
    parser = _ArgumentParser(description=__doc__, parents=[display_parser])
    parser.add_argument("--config", type=Path, help="Simulation JSON (defaults to ./simulation.json when invoked without arguments)")
    parser.add_argument("--scenario")
    parser.add_argument("--dt", type=float)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--initial-yaw-deg", type=float)
    parser.add_argument("--config-overrides")
    parser.add_argument("--output-dir")
    parser.add_argument("--resume", type=Path)
    try:
        _, run_tokens = display_parser.parse_known_args(tokens, namespace=display)
        options = parser.parse_args(tokens if run_tokens else [*tokens, "--config", "simulation.json"])
        if options.config is not None:
            if any(v is not None for k, v in vars(options).items() if k not in ("config", "format")):
                raise ValueError("--config cannot be combined with other options")
            load_run(options)
        elif options.scenario is None:
            options.scenario = "hover"
    except (ValueError, OSError) as error:
        _print_summary({"scenario": None, "case": None, "output_dir": None, "passed": False,
                        "checks": {}, "crossings": {}, "status": "parameter_error", "error": str(error)},
                       _output_format(display.format))
        return 2

    output_format = _output_format(options.format)
    progress = TerminalProgress(sys.stderr) if output_format == "table" and sys.stderr.isatty() else None

    stop = Event()
    signals = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in signals}
    try:
        code, summary = execute(
            options, resource_root=Path(__file__).resolve().parents[1], cancelled=stop.is_set,
            progress=None if progress is None else progress.advance,
            saving=None if progress is None else progress.saving,
        )
    finally:
        if progress is not None:
            progress.clear()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    _print_summary(summary, output_format)
    # The table reports execution status. JSON callers still use scenario-based exit codes.
    if output_format == "table" and summary["status"] == "complete":
        return 0
    return code


def _output_format(explicit):
    return explicit or ("table" if sys.stdout.isatty() else "json")


def _print_summary(summary, output_format):
    if output_format == "table":
        print(format_summary(summary))
    else:
        print(json.dumps(json_ready(summary), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    raise SystemExit(main())

"""Execute a single isolated plant trial with the standard run and archive path."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from amphisim.simulation.job import execute


def run_trial(scenario, inputs, output, request=None, overrides=None, *, model_options=None):
    options = SimpleNamespace(scenario=scenario, output_dir=str(output), overrides=overrides,
                              config_overrides=None, dt=None, duration=None, initial_yaw_deg=None)
    return execute(options, resource_root=inputs, cancelled=lambda: False, plant_trial=request, model_options=model_options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--factor", required=True)
    parser.add_argument("--multiplier", type=float, required=True)
    args = parser.parse_args()
    code, report = run_trial(args.scenario, args.inputs, args.output_dir,
                             dict(factor=args.factor, multiplier=args.multiplier))
    print(json.dumps(report, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())

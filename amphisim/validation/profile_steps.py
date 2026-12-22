"""Profile the first 100 consecutive steps of each simulated second."""

import argparse
import cProfile
from pathlib import Path
import pstats

from amphisim.configuration import ScenarioResolver
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.simulation.step import step, Workspace


def profile(inputs):
    config = ScenarioResolver(inputs).resolve("spectrum_coupled_exit",
        overrides={"model_versions": {"wake_period_s": .01}})
    model = prepare(config, inputs)
    state, _ = initialize(model)
    workspace = Workspace()
    profiler = cProfile.Profile()
    stride = round(1 / model.clock.dt_s)
    for index in range(model.clock.intervals):
        if index % stride == 0:
            profiler.enable()
        _, state = step(model, state, None, workspace, advance=True)
        if index % stride == 99:
            profiler.disable()
    pstats.Stats(profiler).strip_dirs().sort_stats("cumtime").print_stats(90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    profile(parser.parse_args().inputs)

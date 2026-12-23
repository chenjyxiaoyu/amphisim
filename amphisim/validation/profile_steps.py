"""Profile the first 100 consecutive steps of each simulated second."""

import argparse
import cProfile
from pathlib import Path
import pstats

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.simulation.step import step, Workspace

# Each row is an individual function, so cumulative times may overlap.
STAGES = {
    "physics_step": (("simulation/step.py", "step"),),
    "water_and_loads": (("simulation/water.py", "sample"),),
    "wave_surface": (("environment/water_surface.py", "sample"), ("environment/local_surface.py", "sample")),
    "disk_wetting": (("propeller/disk.py", "sampled_wetting"),),
    "sectional_hull": (("hydrodynamics/hull_loads.py", "assemble_wet_hull"),
                       ("hydrodynamics/hull_loads.py", "distributed_pressure")),
    "bus_and_shaft": (("amphisim/motor.py", "solve_shared_bus"), ("amphisim/motor.py", "advance")),
    "record": (("simulation/run.py", "_sample_row"), ("results/recording.py", "write"),
               ("results/wake.py", "write")),
}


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


class ArchiveProfile:
    """Profile consecutive intervals through the normal archive-producing entry point."""

    def __init__(self, reference):
        with np.load(reference / "history.npz") as history:
            fractions = history["disk_wet_fraction"]
        self.regimes = {}
        self.windows = []
        for second in range(10):
            start = 1000 * second + 1
            counts = dict.fromkeys(("all_wet", "interface", "all_dry"), 0)
            for index in range(start, start + 100):
                wet = fractions[index]
                regime = "all_wet" if (wet == 1).all() else "all_dry" if (wet == 0).all() else "interface"
                self.regimes[index] = regime
                counts[regime] += 1
            self.windows.append({"simulated_second": second, "first_step": start,
                                 "last_step": start + 99, "counts": counts})
        self.profilers = {regime: cProfile.Profile() for regime in sorted(set(self.regimes.values()))}
        self.active = None

    def progress(self, next_index, intervals):
        if self.active is not None:
            self.active.disable()
        regime = self.regimes.get(next_index)
        self.active = self.profilers.get(regime)
        if self.active is not None:
            self.active.enable()

    def publish(self, target):
        from amphisim.validation.paired_trials import write

        if set(self.profilers) != {"all_wet", "interface", "all_dry"}:
            raise ValueError("profile windows must cover all three disk wetting regimes")
        results = {}
        for regime, profiler in self.profilers.items():
            profiler.disable()
            stats = pstats.Stats(profiler)
            stats.dump_stats(str(target / f"{regime}.pstats"))
            functions = [{"file": file, "line": line, "name": name, "primitive_calls": data[0],
                          "calls": data[1], "self_s": data[2], "cumulative_s": data[3]}
                         for (file, line, name), data in stats.stats.items()]
            results[regime] = {
                "sample_count": sum(phase == regime for phase in self.regimes.values()),
                "stages": {stage: [row for row in functions if any(
                    row["file"].endswith(path) and row["name"] == name for path, name in locators)]
                    for stage, locators in STAGES.items()},
                "functions": sorted(functions, key=lambda row: row["cumulative_s"], reverse=True),
            }
        write(target / "hotspots.json", {"windows": self.windows, "regimes": results})

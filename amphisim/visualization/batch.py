"""Render committed batch trajectory bounds and spatial arrival counts."""

import argparse
from pathlib import Path

import numpy as np


def render_statistics(batch_directory, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    source = Path(batch_directory) / "trajectory_statistics.npz"
    with np.load(source, allow_pickle=False) as archive:
        time = archive["time_s"]
        lower, upper = archive["position_quantiles_m"]
        rings = archive.get("rings_world_m")
        sections = archive.get("sections_m")
        counts = archive.get("arrival_count")
    figure = Figure(figsize=(11, 7), layout="constrained")
    FigureCanvasAgg(figure)
    for i, label in enumerate("XYZ"):
        axes = figure.add_subplot(3, 2, 2*i + 1)
        axes.fill_between(time, lower[:, i], upper[:, i], alpha=.35)
        axes.set(ylabel=f"{label} (m)", xlabel="Time (s)")
    if rings is not None:
        axes = figure.add_subplot(2, 2, 2, projection="3d")
        for ring in rings[::5]:
            if np.isfinite(ring).all():
                axes.plot(*ring.T, color="C0", alpha=.5)
        axes.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
        axes = figure.add_subplot(2, 2, 4)
        axes.plot(sections, counts)
        axes.set(xlabel="Reference distance (m)", ylabel="Arrivals")
    with Path(output).open("xb") as stream:
        figure.savefig(stream, format="png", dpi=130)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True)
    parser.add_argument("--output", required=True)
    options = parser.parse_args(argv)
    try:
        render_statistics(options.batch_dir, options.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

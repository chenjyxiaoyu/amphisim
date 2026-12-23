"""Offline native-clock diagnostic figure for M2."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np


def plot_comparison(histories, ids, path):
    j = ids.index("M2")
    figure = Figure(figsize=(10, 10), layout="constrained")
    axes = figure.subplots(5, sharex=False)
    for h in histories:
        t = h["t"]
        label = f"{1000*(t[1]-t[0]):g} ms"
        for axis, (key, unit) in zip(axes, (
            ("height_background_m", "Background (mm)"), ("height_background_m", "Grazing (mm)"),
            ("height_local_m", "Local (mm)"), ("T", "Thrust (N)"), ("Q", "Torque (N m)"))):
            scale = 1000 if key.startswith("height") else 1
            axis.plot(t, scale*h[key][:, j], label=label, lw=1.2)
            axis.set_ylabel(unit)
    for axis in axes:
        axis.set_xlim(4, 4.8)
        axis.grid(alpha=.2)
    axes[1].set(xlim=(4.165, 4.22), ylim=(-.5, .5))
    axes[1].axhline(0, color="black", lw=.7)
    axes[0].legend()
    axes[-1].set_xlabel("Time (s)")
    figure.suptitle("M2 | Spectrum exit | Control 2 ms, wake 10 ms")
    figure.savefig(path, dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads((args.source / "coarse/report.json").read_text())
    with np.load(args.source / "coarse/segment.npz") as coarse, np.load(args.source / "fine/segment.npz") as fine:
        with args.output.open("xb") as stream:
            plot_comparison((coarse, fine), report["rotor_ids"], stream)

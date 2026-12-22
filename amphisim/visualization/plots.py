"""Headless plots of the recorded dry-air hover trajectory."""

from pathlib import Path

import numpy as np


def render_hover(directory: Path, history, config: dict) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    t = history["t"]
    position = history["position_world_m"]
    target_z = config["resolved_config"]["scenario"]["reference"]["target_z_m"]
    figure = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(4, 1, sharex=True)
    reference = history.get("reference_position_world_m", np.broadcast_to([0, 0, target_z], position.shape))
    for axis, label, values, target in zip(axes[:3], "XYZ", position.T, reference.T, strict=True):
        axis.plot(t, values, label="Actual")
        axis.plot(t, target, linestyle="--", color="0.45", label="Reference")
        axis.set_ylabel(f"{label} (m)")
    axes[0].legend()
    w, x, y, z = history["quaternion_wxyz"].T
    roll = np.arctan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
    pitch = np.arcsin(np.clip(2 * (w*y - z*x), -1, 1))
    yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    axes[3].plot(t, np.rad2deg(np.column_stack((roll, pitch, yaw))))
    axes[3].legend(["Roll", "Pitch", "Yaw"])
    axes[3].set_ylabel("Attitude (deg)")
    axes[-1].set_xlabel("Time (s)")
    figure.savefig(directory / "time_series.png", dpi=120)

    figure = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(5, 1, sharex=True)
    for axis, key, label in zip(axes, ["duty", "rpm", "I", "T", "Q"], ["Duty", "Speed (rpm)", "Current (A)", "Thrust (N)", "Torque (N·m)"], strict=True):
        axis.plot(t, np.asarray(history[key]))
        axis.set_ylabel(label)
    axes[0].legend(config["rotor_ids"])
    axes[-1].set_xlabel("Time (s)")
    figure.savefig(directory / "control_history.png", dpi=120)


def render_archive(directory, output):
    """Plot archived position and optional full rotor diagnostics."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from amphisim.results.reader import open_archive

    archive = open_archive(directory)
    archive.require("trajectory")
    output = Path(output)
    output.mkdir()
    if "diagnostics" in archive.capabilities:
        render_hover(output, archive.history, archive.config)
    h = archive.history
    figure = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(projection="3d")
    axis.plot(*h["position_world_m"].T, label="Actual")
    if "reference_position_world_m" in h:
        axis.plot(*h["reference_position_world_m"].T, label="Reference")
    axis.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    axis.legend()
    figure.savefig(output / "trajectory.png", dpi=120)

"""Reusable analysis panels for the replay window and single-frame drawings."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .water import WAVE_POINTS


class ThrustView:
    def __init__(self, axis, replay):
        self.axis = axis
        self.axes = (axis,)
        for rotor, curve in zip(replay.ids, replay.history["T"].T, strict=True):
            axis.plot(replay.time, curve, linewidth=1.3, label=rotor)
        self.cursor = axis.axvline(replay.time[0], color="#283846", linestyle="--", linewidth=1)
        axis.set(xlabel="Time (s)", ylabel="Thrust (N)", title="Rotor thrust")
        axis.grid(alpha=.2)
        self.legend = axis.legend(ncol=2, loc="upper center", fontsize=8)
        axis.margins(x=.02, y=.22)

    def update(self, frame):
        self.frame = frame
        self.cursor.set_xdata([frame.time_s] * 2)
        for text, rotor, value in zip(self.legend.texts, frame.rotor_ids, frame.thrust_N, strict=True):
            text.set_text(f"{rotor}  {value:.4f} N")
        return self.cursor, self.legend


class WaveView:
    def __init__(self, axes, replay):
        self.axes, self.replay = axes, replay
        chart, scale, *profiles = axes
        self.center = replay.water_center * 100
        self.span = replay.water_range * 150
        palette = LinearSegmentedColormap.from_list("wave_map", ["#12366b", "#158fc1", "#75dedf", "#ffffdc"])
        x, y = replay.bounds[:, :2].T
        pad = np.diff(x)[0] / (2 * (WAVE_POINTS - 1))
        extent = (x[0]-pad, x[1]+pad, y[0]-pad, y[1]+pad)
        self.image = chart.imshow(np.zeros((WAVE_POINTS, WAVE_POINTS)), origin="lower", extent=extent, cmap=palette,
                                  vmin=self.center-self.span, vmax=self.center+self.span, interpolation="bilinear")
        chart.figure.colorbar(self.image, cax=scale, label="Water elevation (cm)", extend="both")
        chart.set(xlim=x, ylim=y, xlabel="X (m)", ylabel="Y (m)", title="Local surface")
        self.contours = None
        self.horizontal = chart.axhline(color="#102d49", ls="--", lw=1)
        self.vertical = chart.axvline(color="#102d49", ls="--", lw=1)
        self.hubs = chart.scatter([], [], edgecolors="white", s=65, zorder=4)
        self.labels = [chart.annotate(name, (0., 0.), xytext=(6, 5), textcoords="offset points",
                                      fontsize=9, bbox=dict(facecolor="white", alpha=.85, edgecolor="none", pad=1))
                       for name in replay.ids]
        self.sections = []
        for i, axis in enumerate(profiles):
            distance = np.linspace(replay.bounds[0, i], replay.bounds[1, i], 201)
            axis.axhline(self.center, color="#98b2c2", lw=.8)
            marker = axis.axvline(color="#335571", ls="--", lw=1)
            fill = axis.fill_between(distance, self.center, self.center, color="#82d9ed", alpha=.55)
            curve, = axis.plot([], [], color="#006c98", lw=2)
            axis.set(xlim=distance[[0, -1]], xlabel=f"{'XY'[i]} (m)", ylabel="Z (cm)")
            axis.grid(alpha=.18)
            self.sections.append((distance, marker, fill, curve))
        for axis in (chart, *profiles):
            axis.tick_params(labelsize=8)
            axis.locator_params(nbins=4)

    def update(self, frame, *, fast):
        self.frame = frame
        chart, _, *profiles = self.axes
        x, y, height = self.replay.display_grid(frame, WAVE_POINTS)
        cm = height * 100
        self.image.set_data(cm)
        if self.contours is not None:
            self.contours.remove()
            self.contours = None
        if not fast and np.ptp(cm) > .01:
            self.contours = chart.contour(x, y, cm, levels=10, colors="white", linewidths=.55, alpha=.65)
        self.horizontal.set_ydata([frame.position_m[1]] * 2)
        self.vertical.set_xdata([frame.position_m[0]] * 2)
        self.hubs.set_offsets(frame.hubs_m[:, :2])
        self.hubs.set_facecolor(frame.blade_colors)
        for label, hub in zip(self.labels, frame.hubs_m, strict=True):
            label.xy = tuple(hub[:2])
        for i, axis in enumerate(profiles):
            distance, marker, fill, curve = self.sections[i]
            line = np.tile(frame.position_m[:2], (len(distance), 1))
            line[:, i] = distance
            values = self.replay.elevation(frame, line) * 100
            marker.set_xdata([frame.position_m[i]] * 2)
            fill.set_data(distance, self.center, values)
            curve.set_data(distance, values)
            low, high = values.min(), values.max()
            axis.set_ylim(min(self.center-self.span, low-.1), max(self.center+self.span, high+.1))
            axis.set_title(f"{'XY'[i]} section   {low:+.1f} to {high:+.1f} cm", fontsize=9)
        return chart, *profiles

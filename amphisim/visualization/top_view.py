"""Fixed world XY projection. The window supplies the frame and optional water grid."""

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import FancyArrowPatch
from matplotlib.textpath import TextToPath


class TopView:
    """Reuse one 2D axis, with fixed bounds and color scale for the full archive."""

    def __init__(self, axis, bounds, airframe, trajectory, *, hide_actual=False,
                 water_center=0., water_range=.04, water_alpha=.4):
        self.axis = axis
        self.axes = (axis,)
        self.water = None
        self.tiles = None
        self.limits = (water_center - water_range, water_center + water_range)
        self.water_alpha = water_alpha
        axis.set(xlim=bounds[:, 0], ylim=bounds[:, 1], aspect="equal",
                 xlabel="X (m)", ylabel="Y (m)", title="Top · XY", facecolor="#f7fafc")
        axis.set_navigate(False)
        axis.set_autoscale_on(False)
        axis.set_axisbelow(True)
        axis.grid(color="#637e92", alpha=.16)
        axis.apply_aspect()
        self.track, = axis.plot(*trajectory[:, :2].T, color="#455c70", alpha=.6,
                                lw=1.3, visible=not hide_actual, zorder=2)
        angles = np.arange(64) * (2 * np.pi / 64)
        circle = np.stack((np.cos(angles), np.sin(angles)), axis=1)
        self.rims = airframe.radius * (circle @ airframe.planes)
        self.nose_length = .68 * np.linalg.norm(airframe.arms[:, :2], axis=1).mean()
        self.disks = PolyCollection([], linewidths=1.6, zorder=3)
        self.arms = LineCollection([], colors="#34495c", linewidths=3, zorder=4)
        axis.add_collection(self.disks)
        axis.add_collection(self.arms)
        self.hubs = axis.scatter([], [], s=48, edgecolors="white", zorder=5)
        self.center, = axis.plot([], [], "o", ms=9, color="#1c3447", mec="white", zorder=6)
        self.heading = FancyArrowPatch((0., 0.), (0., 0.), arrowstyle="-|>", mutation_scale=14,
                                       color="#c33936", lw=2, shrinkA=0, shrinkB=0, zorder=7)
        axis.add_patch(self.heading)
        self.leaders = LineCollection([], colors="#526477", linewidths=.75, zorder=4.5)
        axis.add_collection(self.leaders)
        self.label_sizes = {}
        self.labels = [
            axis.annotate("", (0., 0.), xytext=(0, 0), textcoords="offset points",
                          ha="center", va="center", weight="bold", fontsize=9, zorder=8,
                          bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=.94))
            for _ in airframe.arms
        ]

    def _label_hubs(self, hubs, center, ids, colors):
        # Work in screen points so coincident hubs can keep their exact data anchors.
        points = self.axis.transData.transform(hubs) * (72 / self.axis.figure.dpi)
        occupied = []
        for label, hub, point, name, color in zip(self.labels, hubs, points, ids, colors, strict=True):
            label.xy = tuple(hub)
            label.set_text(name)
            label.set_color(color)
            sx, sy = np.where(hub >= center, 1, -1)
            if name not in self.label_sizes:
                width, height, _ = TextToPath().get_text_width_height_descent(
                    name, label.get_fontproperties(), ismath=False)
                self.label_sizes[name] = (width / 2 + 4, max(8, height / 2 + 4))
            w, h = self.label_sizes[name]
            dx, dy = sx * (w + 10), sy * (h + 7)
            x, y = point + (dx, dy)
            # Step outwards past each conflicting text box, never moving the anchor.
            for u, v, a, b in sorted(occupied, key=lambda box: sy * box[1]):
                if abs(x - u) < w + a and abs(y - v) < h + b:
                    y = v + sy * (h + b)
            label.set_position((dx, y - point[1]))
            occupied.append((x, y, w, h))
        ends = np.array(occupied)[:, :2] * (self.axis.figure.dpi / 72)
        anchors = self.axis.transData.inverted().transform(ends)
        self.leaders.set_segments(list(zip(hubs, anchors, strict=True)))

    def _surface(self, grid):
        if grid is None:
            if self.water is not None:
                self.water.set_visible(False)
            return
        x, y, height = grid
        dx = (x[0, 1] - x[0, 0]) / 2
        dy = (y[1, 0] - y[0, 0]) / 2
        extent = (x[0, 0] - dx, x[0, -1] + dx, y[0, 0] - dy, y[-1, 0] + dy)
        if self.water is None:
            self.water = self.axis.imshow(height, origin="lower", extent=extent, cmap="Blues",
                                          interpolation="bilinear", alpha=self.water_alpha,
                                          vmin=self.limits[0], vmax=self.limits[1])
        else:
            self.water.set_visible(True)
            if tuple(self.water.get_extent()) != extent:
                self.water.set_extent(extent)
            self.water.set_data(height)

    def update(self, frame, grid=None, *, fast=False):
        """Project a shared replay frame and optional (X, Y, elevation) meshgrid in metres."""
        if not self.axis.get_visible():
            return ()
        self.frame = frame
        # AxesImage is included in full background draws even when animated.
        # Use a small reusable QuadMesh for playback so the background stays clean.
        show_tiles = fast and grid is not None
        if self.tiles is not None:
            self.tiles.set_visible(show_tiles)
        if show_tiles:
            assert grid is not None
            self._surface(None)
            x, y, height = grid
            if self.tiles is None:
                self.tiles = self.axis.pcolormesh(x, y, height, shading="nearest", cmap="Blues",
                                                  vmin=self.limits[0], vmax=self.limits[1],
                                                  alpha=self.water_alpha)
            else:
                self.tiles.set_array(height)
        else:
            self._surface(grid)
        center = frame.position_m[:2]
        hubs = frame.hubs_m[:, :2]
        colors = frame.blade_colors
        self.arms.set_segments([(center, hub) for hub in hubs])
        self.center.set_data([center[0]], [center[1]])
        self.hubs.set_offsets(hubs)
        self.hubs.set_facecolor(colors)
        self.disks.set_verts(hubs[:, None, :] + (self.rims @ frame.rotation.T)[:, :, :2])
        self.disks.set_edgecolor(colors)
        self.disks.set_facecolor([(color, .12) for color in colors])
        self.layout(frame)
        layers = [self.track, self.disks, self.arms, self.leaders, self.hubs, self.center, self.heading, *self.labels]
        if show_tiles:
            layers.insert(0, self.tiles)
        return tuple(layers)

    def layout(self, frame):
        """Recompute pixel-dependent anchors after a resize, including while paused."""
        center = frame.position_m[:2]
        nose = center + self.nose_length * frame.rotation[:2, 0]
        start, end = self.axis.transData.transform([center, nose])
        self.heading.set_visible(bool(np.linalg.norm(end - start) >= 2.))
        self.heading.set_positions(center, nose)
        self._label_hubs(frame.hubs_m[:, :2], center, frame.rotor_ids, frame.blade_colors)

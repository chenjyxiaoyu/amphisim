"""Full-detail 3D rendering and an incremental projection of the same clipped mesh."""

from typing import NamedTuple

import numpy as np
from matplotlib.artist import Artist
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .airframe import shadows, split_surface
from .water import DETAIL_POINTS

_PALETTE = LinearSegmentedColormap.from_list("surface", ["#064780", "#149dce", "#79dafa", "#e4ffff"])


def _surface_colors(replay, x, y, height):
    level = (height - replay.water_center) / replay.water_range
    dy, dx = np.gradient(height, y[:, 0], x[0])
    # Oblique lighting reveals slopes even close to zero elevation.
    light = np.clip((dx - dy) * .65, -.22, .22)
    return _PALETTE(.57 + .36 * level + light)


def draw_water(axes, replay, x, y, height):
    rgba = _surface_colors(replay, x, y, height)
    axes.plot_surface(x, y, height, facecolors=rgba, alpha=replay.water_alpha, shade=False,
                      rstride=1, cstride=1, linewidth=0, antialiased=False, zorder=1)
    axes.plot_wireframe(x, y, height, rstride=4, cstride=4, color="#12638c",
                        linewidth=.4, alpha=.45 * replay.water_alpha, zorder=1.1)


def _material_group(parts, colors, body_count, blades, submerged):
    group = [(i, face) for i, face in parts if (i >= body_count) == blades]
    materials = np.array([to_rgb(colors[i]) for i, _ in group])
    if submerged and group:
        # Keep a blue tint even outside the projected water patch.
        materials = .76 * materials + .24 * np.array([.09, .56, .73])
    return [face for _, face in group], materials


def draw_parts(axes, parts, colors, body_count, *, submerged):
    for blades in (False, True):
        faces, materials = _material_group(parts, colors, body_count, blades, submerged)
        if not faces:
            continue
        order = (0 if submerged else 3) + (.1 if blades else 0)
        axes.add_collection3d(Poly3DCollection(
            faces, facecolors=materials,
            edgecolors=materials if blades else "#233748", linewidths=.7 if blades else .18,
            shade=not blades, zorder=order))


def _setup(axis, replay, hide_actual, perspective, camera):
    axis.clear()
    axis.computed_zorder = False
    x, y, z = replay.bounds.T
    axis.set(xlim=x, ylim=y, zlim=z, xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    axis.set_box_aspect((1, 1, 1))
    axis.set_proj_type("persp" if perspective else "ortho")
    axis.view_init(*camera)
    if not hide_actual:
        axis.plot(*replay.history["position_world_m"].T, color="#486174", alpha=.55, zorder=-1)


def _inset(axis, bounds):
    inset = axis.inset_axes((.01, .77, .20, .20))
    inset.set(xlim=bounds[:, 0], ylim=bounds[:, 1], aspect="equal", xticks=[], yticks=[],
              facecolor="#caedff")
    inset.set_title("Water · XY", fontsize=7)
    return inset


class _Geometry(NamedTuple):
    colors: list
    above: list
    below: list
    shadow: list
    visible: bool
    profile: np.ndarray | None


def _geometry(replay, frame, grid, section):
    faces, colors = replay.airframe.mesh(frame)
    if grid is None:
        return _Geometry(colors, list(enumerate(faces)), [], [], False, None)

    def elevation(xy):
        return replay.elevation(frame, xy)

    above, below = split_surface(faces, elevation)
    shadow = shadows([face for _, face in above], elevation)
    x, _, height = grid
    low, high = replay.bounds[:, 2]
    visible = height.max() >= low and height.min() <= high
    profile = None
    if visible and section:
        line = np.column_stack((x[0], np.full(x.shape[1], frame.position_m[1])))
        profile = np.column_stack((line, elevation(line)))
    return _Geometry(colors, above, below, shadow, bool(visible), profile)


def draw_frame(axis, replay, frame, *, top=False, hide_actual=False, section=False,
               perspective=True, camera=None, grid=None):
    """Full-detail path shared by the paused window and legacy video exports."""
    _setup(axis, replay, hide_actual, perspective, camera or (90 if top else 25, -60))
    if replay.has_water and grid is None:
        grid = replay.display_grid(frame, DETAIL_POINTS)
    colors, above, below, shadow, visible, profile = _geometry(replay, frame, grid, section)
    body_count = len(replay.airframe.faces)
    draw_parts(axis, below, colors, body_count, submerged=True)
    if visible and grid is not None:
        draw_water(axis, replay, *grid)
        if shadow:
            axis.add_collection3d(Poly3DCollection(shadow, facecolors="#174766", alpha=.16, zorder=2))
        if profile is not None:
            axis.plot(*profile.T, color="navy", linewidth=2.5)
    elif shadow and grid is not None and grid[2].max() < replay.bounds[0, 2]:
        inset = _inset(axis, replay.bounds)
        inset.add_collection(PolyCollection([face[:, :2] for face in shadow],
                                            facecolors="#174766", alpha=.16))
    draw_parts(axis, above, colors, body_count, submerged=False)
    for hub, rotor in zip(frame.hubs_m, frame.rotor_ids, strict=True):
        axis.text(*hub, rotor, color="#162c42", fontsize=8, va="bottom", zorder=5)
    axis.set_title(f"{frame.time_s:.3f} s")


def _project(points, matrix):
    clip = points @ matrix[:, :3].T + matrix[:, 3]
    if not np.isfinite(clip).all() or np.any(clip[..., 3] <= 1e-12):
        raise ValueError("replay geometry outside the camera projection")
    return clip[..., :3] / clip[..., 3:]


def _polygons(collection, faces, matrix, colors=None):
    collection.set_visible(bool(faces))
    if not faces:
        return
    lengths = np.fromiter(map(len, faces), dtype=int)
    starts = np.cumsum(lengths) - lengths
    points = _project(np.concatenate(faces), matrix)
    depth = np.add.reduceat(points[:, 2], starts) / lengths
    order = np.argsort(-depth, kind="stable")
    paths = np.split(points[:, :2], starts[1:])
    collection.set_verts([paths[i] for i in order])
    if colors is not None:
        collection.set_facecolor(colors[order])


class _ProjectedMesh(Artist):
    """Draw 2D collections in projected axis coordinates, even on toolbar redraws."""

    def __init__(self, axis, replay):
        super().__init__()
        self.axis = axis
        self.replay = replay
        self.parts = [PolyCollection([], edgecolors="face" if blades else "#233748",
                                     linewidths=.7 if blades else .18)
                      for blades in (False, True, False, True)]
        self.surface = PolyCollection([], alpha=replay.water_alpha, antialiased=False, linewidths=0)
        self.wires = LineCollection([], colors="#12638c", linewidths=.4, alpha=.45 * replay.water_alpha)
        self.shadow = PolyCollection([], facecolors="#174766", alpha=.16)
        self.section = LineCollection([], colors="navy", linewidths=2.5)
        self.layers = [*self.parts[:2], self.surface, self.wires, self.shadow, self.section, *self.parts[2:]]
        for layer in self.layers:
            layer.set_figure(axis.figure)
            layer.set_transform(axis.transData)
            layer.set_clip_box(axis.bbox)
        self.labels = [axis.text2D(0, 0, name, color="#162c42", fontsize=8, va="bottom", zorder=5)
                       for name in replay.ids]
        self.inset = None
        self.matrix = None
        self.count = 0
        self.set_zorder(2)
        axis.add_artist(self)

    def set_frame(self, frame, grid, section):
        self.frame, self.grid = frame, grid
        self.geometry = _geometry(self.replay, frame, grid, section)
        shadow = self.geometry.shadow
        offscreen = bool(shadow) and grid[2].max() < self.replay.bounds[0, 2]
        if offscreen and self.inset is None:
            self.inset = _inset(self.axis, self.replay.bounds)
            self.footprint = self.inset.add_collection(PolyCollection([], facecolors="#174766", alpha=.16))
        if self.inset is not None:
            self.inset.set_visible(offscreen)
            if offscreen:
                self.footprint.set_verts([face[:, :2] for face in shadow])
        self.matrix = None

    def _water(self, matrix):
        x, y, height = self.grid
        n = len(x)
        if self.count != n:
            self.count = n
            corners = np.arange(n*n).reshape(n, n)[:-1, :-1].ravel()
            self.cells = corners[:, None] + [0, 1, n+1, n]
        points = _project(np.stack(self.grid, axis=-1), matrix)
        cells = points.reshape(-1, 3)[self.cells]
        order = np.argsort(-cells[:, :, 2].mean(axis=1), kind="stable")
        self.surface.set_verts(cells[order, :, :2])
        colors = _surface_colors(self.replay, x, y, height)
        self.surface.set_facecolor(colors[:-1, :-1].reshape(-1, 4)[order])
        self.wires.set_segments([*points[::4, :, :2], *points[:, ::4, :2].swapaxes(0, 1)])

    def _prepare(self, matrix):
        colors, above, below, shadow, visible, profile = self.geometry
        body_count = len(self.replay.airframe.faces)
        for i, layer in enumerate(self.parts):
            parts = below if i < 2 else above
            faces, materials = _material_group(parts, colors, body_count, bool(i % 2), i < 2)
            _polygons(layer, faces, matrix, materials)
        self.surface.set_visible(visible)
        self.wires.set_visible(visible)
        if visible:
            self._water(matrix)
        _polygons(self.shadow, shadow if visible else [], matrix)
        self.section.set_segments([] if profile is None else [_project(profile, matrix)[:, :2]])
        for label, point in zip(self.labels, _project(self.frame.hubs_m, matrix), strict=True):
            label.set_position(point[:2])

    def draw(self, renderer):
        matrix = self.axis.get_proj()
        if self.matrix is None or not np.array_equal(matrix, self.matrix):
            self._prepare(matrix)
            self.matrix = matrix
        for layer in self.layers:
            layer.draw(renderer)


class SceneAxes:
    def __init__(self, axis, replay, *, hide_actual=False):
        self.axis, self.replay, self.hide_actual = axis, replay, hide_actual
        self.perspective = True
        self.section = False
        self.mesh = None
        axis.view_init(25, -60)

    def update(self, frame, grid, *, fast):
        axis = self.axis
        camera = (axis.elev, axis.azim, axis.roll)
        self.frame = frame
        if not fast:
            self.mesh = None
            draw_frame(axis, self.replay, frame, hide_actual=self.hide_actual, section=self.section,
                       perspective=self.perspective, camera=camera, grid=grid)
            return ()
        if self.mesh is None:
            _setup(axis, self.replay, self.hide_actual, self.perspective, camera)
            self.mesh = _ProjectedMesh(axis, self.replay)
        axis.set_proj_type("persp" if self.perspective else "ortho")
        self.mesh.set_frame(frame, grid, self.section)
        artists = [self.mesh, *self.mesh.labels]
        if self.mesh.inset is not None and self.mesh.inset.get_visible():
            artists.append(self.mesh.inset)
        return tuple(artists)

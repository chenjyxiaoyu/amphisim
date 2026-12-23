"""Inspect and render synchronized frames using only a completed archive."""

import argparse
import json
import sys
from time import monotonic
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .airframe import AIR, WATER, Airframe, shadows, split_surface
from amphisim.vehicle.geometry import replay_pose
from amphisim.environment.spectrum import Components
from amphisim.environment.wake_grid import depression
from amphisim.environment.water_surface import LinearWaves, StillWater
from amphisim.results.reader import open_archive


@dataclass(frozen=True, slots=True)
class ReplayFrame:
    time_s: float
    position_m: np.ndarray
    quaternion_wxyz: np.ndarray
    rotation: np.ndarray
    hubs_m: np.ndarray
    rotor_ids: tuple[str, ...]
    phase_rad: np.ndarray
    wake_frame: int | None
    thrust_N: np.ndarray
    blade_colors: tuple[str, ...]


class Replay:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.archive = open_archive(directory)
        self.archive.require("replay")
        meta = self.archive.config
        self.history = h = self.archive.history
        self.time = h["t"]
        resolved = meta["resolved_config"]
        vehicle = resolved["vehicle"]
        rotors = vehicle["rotors"]
        self.ids = tuple(meta["rotor_ids"])
        self.arms = np.array([rotor["position_mount_m"] for rotor in rotors]) - vehicle["mass_properties"]["center_of_mass_mount_m"]
        if "mount_geometry" in meta:
            self.arms = np.asarray(meta["mount_geometry"]["hub_arm_body_m"], dtype=float)
        self.axes = np.array([rotor["thrust_axis_body"] for rotor in rotors])
        self.radius = meta.get("rotor_radius_m", resolved["propulsion"]["propeller"]["params"]["D"] / 2)
        self.airframe = Airframe(self.arms, self.axes, self.radius)
        self.motion_bounds = self.airframe.bounds(h)
        self.set_view()
        self.scenario = resolved["scenario"]
        self.omega = h["rpm"] * (np.pi / 30) * [rotor["spin"] for rotor in rotors]
        increment = np.diff(self.time)[:, None] * (self.omega[1:] + self.omega[:-1]) / 2
        self.phase = np.vstack((np.zeros(4), increment.cumsum(axis=0)))
        waves = meta["wave_components"]
        env = resolved["environment"]
        self.surface = (LinearWaves(Components.from_fixed(waves), env["gravity_mps2"])
                        if isinstance(waves, dict) and "omega_radps" in waves
                        else StillWater(env["water_surface"].get("height_m", 0.)))
        self.wake = self.archive.wake
        self.water_alpha = .40
        self.has_water = meta["archive_kind"] != "dry_hover_core_v1"
        # Hold the colour scale constant across the whole recording.
        if isinstance(self.surface, LinearWaves):
            self.water_center = 0.
            self.water_range = max(.005, np.linalg.norm(self.surface.components.amplitude_m))
        else:
            self.water_center = self.surface.height_m
            self.water_range = .04

    def set_view(self, z_limits=None):
        """Enclose the full sweep in a fixed cube without stretching the vehicle."""
        low, high = self.motion_bounds
        center = (low + high) / 2
        half = np.max(high - low) / 2
        if z_limits is not None:
            bottom, top = z_limits
            center[2] = (bottom + top) / 2
            half = max(half, (top - bottom) / 2, center[2] - low[2], high[2] - center[2])
        self.bounds = np.array([center - half, center + half])

    def frame(self, time_s):
        if not np.isfinite(time_s) or not self.time[0] <= time_s <= self.time[-1]:
            raise ValueError("replay time is outside the recorded interval")
        left = int(np.searchsorted(self.time, time_s, side="right") - 1)
        right = min(left + 1, len(self.time) - 1)
        dt = time_s - self.time[left]
        ratio = dt / (self.time[right] - self.time[left]) if right != left else 0.
        position = self.history["position_world_m"]
        p = (1 - ratio) * position[left] + ratio * position[right]
        q0, q1 = self.history["quaternion_wxyz"][[left, right]]
        q, rotation, hubs = replay_pose(p, q0, q1, ratio, self.arms)
        phase = self.phase[left] + dt * (self.omega[left] + ratio * (self.omega[right] - self.omega[left]) / 2)
        index = None if self.wake is None else int(self.wake["sample_frame"][left])
        def interpolate(key):
            values = self.history[key]
            return values[left] + ratio * (values[right] - values[left])

        colors = (AIR,) * len(self.ids)
        if "height_local_m" in self.history:
            colors = tuple(AIR if h >= 0 else WATER for h in interpolate("height_local_m"))
        return ReplayFrame(float(time_s), p, q, rotation, hubs, self.ids, phase, index,
                           interpolate("T"), colors)

    def elevation(self, frame, xy):
        points = np.concatenate((xy, np.zeros((*xy.shape[:-1], 1))), axis=-1)
        if isinstance(self.surface, LinearWaves):
            batch = points.reshape(-1, 3)
            sample = self.surface.sample(batch, frame.time_s, geometry_only=slice(None))
            eta = sample.eta_m.reshape(points.shape[:-1])
        else:
            eta = self.surface.sample(points, frame.time_s).eta_m
        if frame.wake_frame is not None:
            from scipy.ndimage import map_coordinates

            wake, index = self.wake, frame.wake_frame
            ij = ((xy - wake["lower_xy_m"][index]) / wake["dx_m"])[..., ::-1]
            height = wake["height_m"][index]
            if "rate_mps" in wake:
                height = height + (frame.time_s - wake["time_s"][index]) * wake["rate_mps"][index]
            eta = eta + map_coordinates(height, np.moveaxis(ij.reshape(-1, 2), -1, 0), order=1,
                                        mode="constant", cval=0.).reshape(eta.shape)
        left = np.searchsorted(self.time, frame.time_s, side="right") - 1
        if self.scenario["wake_model"] == "analytic":
            if "analytic_wake_depth_m" not in self.history:
                raise ValueError("archive is missing committed analytic wake depth")
            eta += depression(points, frame.hubs_m[:, :2], np.zeros((4, 2)),
                              self.history["wake_width_m"][left], 0.,
                              self.history["analytic_wake_depth_m"][left], 0.)[0]
        if self.scenario.get("rotor_vortex", True) and "vortex_depth_m" in self.history:
            eta += depression(points, frame.hubs_m[:, :2], np.zeros((4, 2)), .5 * self.radius,
                              0., self.history["vortex_depth_m"][left], 0.)[0]
        return eta


def water_grid(replay, frame, count):
    x, y = np.meshgrid(*(np.linspace(lo, hi, count) for lo, hi in replay.bounds.T[:2]))
    return x, y, replay.elevation(frame, np.stack((x, y), axis=-1))


def draw_water(axes, replay, x, y, height):
    from matplotlib.colors import LinearSegmentedColormap

    level = (height - replay.water_center) / replay.water_range
    dy, dx = np.gradient(height, y[:, 0], x[0])
    # Oblique lighting reveals slopes even close to zero elevation.
    light = np.clip((dx - dy) * .65, -.22, .22)
    palette = LinearSegmentedColormap.from_list("surface", ["#064780", "#149dce", "#79dafa", "#e4ffff"])
    rgba = palette(.57 + .36 * level + light)
    axes.plot_surface(x, y, height, facecolors=rgba, alpha=replay.water_alpha, shade=False,
                      rstride=1, cstride=1, linewidth=0, antialiased=False, zorder=1)
    axes.plot_wireframe(x, y, height, rstride=4, cstride=4, color="#12638c",
                        linewidth=.4, alpha=.45 * replay.water_alpha, zorder=1.1)


def draw_waves(panels, replay, time_s):
    from matplotlib.colors import LinearSegmentedColormap

    chart, scale, *profiles = panels
    for axis in panels:
        axis.clear()
    frame = replay.frame(time_s)
    x, y, height = water_grid(replay, frame, 101)
    cm = height * 100
    center = replay.water_center * 100
    span = replay.water_range * 100 * 1.5
    palette = LinearSegmentedColormap.from_list("wave_map", ["#12366b", "#158fc1", "#75dedf", "#ffffdc"])
    image = chart.imshow(cm, origin="lower", extent=replay.bounds[:, :2].T.ravel(),
                         cmap=palette, vmin=center-span, vmax=center+span, interpolation="bilinear")
    chart.figure.colorbar(image, cax=scale, label="Water elevation (cm)", extend="both")
    if np.ptp(cm) > .01:
        chart.contour(x, y, cm, levels=10, colors="white", linewidths=.55, alpha=.65)
    chart.set(xlabel="X (m)", ylabel="Y (m)", title=f"Local surface   ·   {time_s:.3f} s")
    chart.axhline(frame.position_m[1], color="#102d49", ls="--", lw=1)
    chart.axvline(frame.position_m[0], color="#102d49", ls="--", lw=1)
    for hub, rotor, color in zip(frame.hubs_m, frame.rotor_ids, frame.blade_colors, strict=True):
        chart.scatter(*hub[:2], color=color, edgecolors="white", s=65, zorder=4)
        chart.annotate(rotor, hub[:2], xytext=(6, 5), textcoords="offset points",
                       fontsize=9, bbox=dict(facecolor="white", alpha=.85, edgecolor="none", pad=1))
    for i, axis in enumerate(profiles):
        label = "XY"[i]
        distance = np.linspace(*replay.bounds[:, i], 201)
        line = np.tile(frame.position_m[:2], (len(distance), 1))
        line[:, i] = distance
        values = replay.elevation(frame, line) * 100
        axis.axhline(center, color="#98b2c2", lw=.8)
        axis.axvline(frame.position_m[i], color="#335571", ls="--", lw=1)
        axis.fill_between(distance, center, values, color="#82d9ed", alpha=.55)
        axis.plot(distance, values, color="#006c98", lw=2)
        axis.set(xlim=distance[[0, -1]], ylim=(min(center-span, values.min()-.1),
                 max(center+span, values.max()+.1)), xlabel=f"{label} (m)", ylabel="Z (cm)")
        axis.set_title(f"{label} section    {values.min():+.1f} to {values.max():+.1f} cm", fontsize=10)
        axis.grid(alpha=.18)


def draw_parts(axes, parts, colors, body_count, *, submerged):
    from matplotlib.colors import to_rgb
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    # A small blue tint also covers submerged parts outside the projected water patch.
    for blades in (False, True):
        group = [(i, face) for i, face in parts if (i >= body_count) == blades]
        if not group:
            continue
        materials = np.array([to_rgb(colors[i]) for i, _ in group])
        if submerged:
            materials = .76 * materials + .24 * np.array([.09, .56, .73])
        order = (0 if submerged else 3) + (.1 if blades else 0)
        axes.add_collection3d(Poly3DCollection(
            [face for _, face in group], facecolors=materials,
            edgecolors=materials if blades else "#233748", linewidths=.7 if blades else .18,
            shade=not blades, zorder=order))


def draw(axes, replay, time_s, *, top=False, hide_actual=False, section=False, perspective=True):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    frame = replay.frame(time_s)
    axes.clear()
    axes.computed_zorder = False
    limits = replay.bounds.T
    faces, colors = replay.airframe.mesh(frame)
    if replay.has_water:
        x, y, height = water_grid(replay, frame, 41)
        def elevation(xy):
            return replay.elevation(frame, xy)

        above, below = split_surface(faces, elevation)
        draw_parts(axes, below, colors, len(replay.airframe.faces), submerged=True)
        shadow = shadows([face for _, face in above], elevation)
        if height.max() < limits[2, 0] and shadow:
            # The water is below the fixed motion envelope. Keep world limits intact.
            from matplotlib.collections import PolyCollection

            inset = axes.inset_axes((.01, .77, .20, .20))
            inset.set(xlim=limits[0], ylim=limits[1], aspect="equal", xticks=[], yticks=[],
                      facecolor="#caedff")
            inset.set_title("Water · XY", fontsize=7)
            inset.add_collection(PolyCollection([face[:, :2] for face in shadow],
                                                facecolors="#174766", alpha=.16))
        elif height.max() >= limits[2, 0] and height.min() <= limits[2, 1]:
            draw_water(axes, replay, x, y, height)
            if shadow:
                axes.add_collection3d(Poly3DCollection(shadow, facecolors="#174766", alpha=.16, zorder=2))
            if section:
                line = np.column_stack((x[0], np.full(x.shape[1], frame.position_m[1])))
                axes.plot(*line.T, replay.elevation(frame, line), color="navy", linewidth=2.5)
    else:
        above = list(enumerate(faces))
    if not hide_actual:
        axes.plot(*replay.history["position_world_m"].T, color="#486174", alpha=.55, zorder=-1)
    draw_parts(axes, above, colors, len(replay.airframe.faces), submerged=False)
    for hub, rotor in zip(frame.hubs_m, frame.rotor_ids, strict=True):
        axes.text(*hub, rotor, color="#162c42", fontsize=8, va="bottom", zorder=5)
    axes.set(xlim=limits[0], ylim=limits[1], zlim=limits[2],
             xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title=f"{time_s:.3f} s")
    axes.set_box_aspect((1, 1, 1))
    axes.set_proj_type("persp" if perspective else "ortho")
    axes.view_init(90 if top else 25, -60)


def draw_thrust(axis, replay, time_s):
    frame = replay.frame(time_s)
    axis.clear()
    for rotor, curve, value in zip(frame.rotor_ids, replay.history["T"].T, frame.thrust_N, strict=True):
        axis.plot(replay.time, curve, linewidth=1.3, label=f"{rotor}  {value:.4f} N")
    axis.axvline(time_s, color="#283846", linestyle="--", linewidth=1)
    axis.set(xlabel="Time (s)", ylabel="Thrust (N)", title=f"Rotor thrust   ·   {time_s:.3f} s")
    axis.grid(alpha=.2)
    axis.legend(ncol=2, loc="upper center", fontsize=8)
    axis.margins(x=.02, y=.22)


def export_video(replay, path, *, fps=24, speed=1., views=False, hide_actual=False, combined=False):
    import imageio_ffmpeg
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if type(fps) is not int or fps < 1 or not np.isfinite(speed) or speed <= 0:
        raise ValueError("fps and speed must be positive")
    if combined and views:
        raise ValueError("select either a thrust panel or a second view")
    columns = 2 if views or combined else 1
    width = 10 if views else 6 * columns
    figure = Figure(figsize=(width, 5), dpi=100)
    canvas = FigureCanvasAgg(figure)
    axes = [figure.add_subplot(1, columns, i + 1, projection="3d") for i in range(2 if views else 1)]
    panel = figure.add_subplot(122) if combined else None
    count = max(2, round((replay.time[-1] - replay.time[0]) * fps / speed)) if len(replay.time) > 1 else 1
    times = np.linspace(replay.time[0], replay.time[-1], count)
    path = Path(path)
    if path.suffix.lower() != ".mp4":
        raise ValueError("video output must end in .mp4")
    with path.open("xb"):
        pass
    writer = imageio_ffmpeg.write_frames(str(path), canvas.get_width_height(), fps=fps, pix_fmt_in="rgba",
                                        macro_block_size=2, codec="libx264")
    try:
        writer.send(None)
        for time_s in times:
            for i, axis in enumerate(axes):
                draw(axis, replay, time_s, top=bool(i), hide_actual=hide_actual)
            if panel is not None:
                draw_thrust(panel, replay, time_s)
            canvas.draw()
            writer.send(np.asarray(canvas.buffer_rgba()))
        writer.close()
        if not path.stat().st_size:
            raise ValueError("video encoder produced an empty file")
    except BaseException:
        writer.close()
        path.unlink()
        raise
    return times


def _latest(root=Path("runs")):
    candidates = []
    for path in root.rglob("config.json"):
        try:
            if any((parent / ".incomplete").exists() for parent in path.parents if parent.is_relative_to(root)):
                continue
            candidates.append((path.stat().st_mtime_ns, path))
        except FileNotFoundError:
            continue
    for _, path in sorted(candidates, reverse=True):
        try:
            return Replay(path.parent)
        except (ValueError, OSError, KeyError, TypeError, IndexError):
            continue
    raise ValueError(f"no complete replay-capable archive under {root}")


@dataclass(frozen=True)
class ReplayOptions:
    replay: Replay
    window: bool
    speed: float
    fps: int
    plots_dir: Path | None
    video: Path | None
    combined_video: Path | None


def load_config(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("replay config must be an object")
    data.pop("_说明", None)
    paths = {}
    for field in ("run_dir", "output_root", "plots_dir", "video", "combined_video"):
        if field in data:
            value = data.pop(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field}: expected a nonempty path")
            paths[field] = path.parent / Path(value).expanduser()
    if ("run_dir" in paths) == ("output_root" in paths):
        raise ValueError("specify exactly one of run_dir and output_root")
    window = data.pop("window", True)
    speed = data.pop("speed", 1.)
    fps = data.pop("fps", 24)
    water_alpha = data.pop("water_alpha", .40)
    if type(water_alpha) not in (float, int) or not 0 <= water_alpha <= 1:
        raise ValueError("water_alpha: expected a number from 0 to 1")
    z_limits = data.pop("z_limits_m", None)
    if z_limits is not None:
        if (not isinstance(z_limits, list) or len(z_limits) != 2
                or not all(type(v) in (float, int) and np.isfinite(float(v)) for v in z_limits)
                or z_limits[0] >= z_limits[1]):
            raise ValueError("z_limits_m: expected [lower, upper] in increasing order")
    if data:
        raise ValueError(f"unknown replay field: {next(iter(data))}")
    if type(window) is not bool:
        raise ValueError("window must be boolean")
    if type(speed) not in (float, int) or not np.isfinite(float(speed)) or speed <= 0:
        raise ValueError("speed must be positive")
    if type(fps) is not int or fps < 1:
        raise ValueError("fps must be a positive integer")
    if not window and len(paths) == 1:
        raise ValueError("window disabled without an export")
    for field in ("plots_dir", "video", "combined_video"):
        if field in paths and paths[field].exists():
            raise ValueError(f"{field}: output already exists: {paths[field]}")
    for field in ("video", "combined_video"):
        if field in paths and paths[field].suffix.lower() != ".mp4":
            raise ValueError(f"{field} must end in .mp4")
    if len(set(p.resolve() for p in paths.values())) != len(paths):
        raise ValueError("input and export paths must be distinct")
    replay = Replay(paths["run_dir"]) if "run_dir" in paths else _latest(paths["output_root"])
    replay.water_alpha = water_alpha
    replay.set_view(z_limits)
    return ReplayOptions(replay, window, speed, fps, paths.get("plots_dir"),
                         paths.get("video"), paths.get("combined_video"))


def run_config(options):
    replay = options.replay
    print(f"Archive: {replay.directory}", flush=True)
    if options.plots_dir:
        from amphisim.visualization.plots import render_archive

        options.plots_dir.parent.mkdir(parents=True, exist_ok=True)
        render_archive(replay.directory, options.plots_dir)
    for path in (options.video, options.combined_video):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            export_video(replay, path, fps=options.fps, speed=options.speed,
                         combined=path == options.combined_video)
    if options.window:
        play(replay, options.speed, False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Replay JSON (defaults to ./replay.json when invoked without arguments)")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--inspect-time", type=float)
    parser.add_argument("--export-mp4", type=Path)
    parser.add_argument("--export-views", action="store_true")
    parser.add_argument("--hide-actual", action="store_true")
    parser.add_argument("--plots-dir", type=Path)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--speed", type=float, default=1.)
    tokens = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(tokens or ["--config", "replay.json"])
    try:
        if args.config is not None:
            if tokens and len(tokens) != (1 if "=" in tokens[0] else 2):
                raise ValueError("--config cannot be combined with other options")
            run_config(load_config(args.config))
            return 0
        latest = _latest() if args.run_dir is None else None
        directory = latest.directory if latest else args.run_dir
        if args.plots_dir is not None:
            from amphisim.visualization.plots import render_archive
            render_archive(directory, args.plots_dir)
        if args.plots_dir is not None and args.inspect_time is None and args.export_mp4 is None:
            return 0
        replay = latest or Replay(directory)
        if args.inspect_time is not None:
            print(replay.frame(args.inspect_time))
        if args.export_mp4 is not None:
            export_video(replay, args.export_mp4, fps=args.fps, speed=args.speed, views=args.export_views, hide_actual=args.hide_actual)
        if args.inspect_time is None and args.export_mp4 is None:
            play(replay, args.speed, args.hide_actual)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")
    return 0


def play(replay, speed, hide_actual):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, Slider

    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("speed must be positive")
    fig = plt.figure(figsize=(9, 7))
    fig.subplots_adjust(bottom=.21)
    panel = fig.add_subplot(111)
    axis = fig.add_subplot(projection="3d")
    slider = Slider(fig.add_axes((.2, .08, .68, .03)), "Time", replay.time[0],
                    max(replay.time[-1], replay.time[0] + 1e-9), valinit=replay.time[0])
    rate = Slider(fig.add_axes((.2, .035, .68, .03)), "Speed", min(.1, speed), max(4., speed), valinit=speed)
    button = Button(fig.add_axes((.01, .06, .14, .055)), "Play/Pause")
    switch = Button(fig.add_axes((.01, .125, .14, .05)), "Thrust [G]")
    wave_panels = []
    if replay.has_water:
        waves_button = Button(fig.add_axes((.17, .125, .14, .05)), "Waves [W]")
        wave_panels = [fig.add_axes(rect) for rect in (
            (.075, .29, .39, .53), (.48, .31, .014, .49),
            (.665, .64, .30, .21), (.665, .29, .30, .21))]
    timer = fig.canvas.new_timer(interval=40)
    playing = False
    last_tick = monotonic()
    top, section, perspective = False, False, True
    view = "3D"
    fig.suptitle("Space play/pause · C first crossing · T top · G thrust · S section · P projection", fontsize=9)

    def redraw(value):
        time_s = min(value, replay.time[-1])
        panel.set_visible(view == "Thrust")
        axis.set_visible(view == "3D")
        for chart in wave_panels:
            chart.set_visible(view == "Waves")
        if view == "Waves":
            draw_waves(wave_panels, replay, time_s)
        elif view == "Thrust":
            draw_thrust(panel, replay, time_s)
        else:
            draw(axis, replay, time_s, top=top, hide_actual=hide_actual,
                 section=section, perspective=perspective)
        fig.canvas.draw_idle()

    def change_panel(target):
        nonlocal view
        view = "3D" if view == target else target
        switch.label.set_text("3D [G]" if view == "Thrust" else "Thrust [G]")
        if wave_panels:
            waves_button.label.set_text("3D [W]" if view == "Waves" else "Waves [W]")
        redraw(slider.val)

    def toggle(_):
        nonlocal playing, last_tick
        playing = not playing
        last_tick = monotonic()

    def tick():
        nonlocal last_tick, playing
        if playing:
            now = monotonic()
            target = slider.val + (now - last_tick) * rate.val
            last_tick = now
            playing = target < replay.time[-1]
            slider.set_val(min(replay.time[-1], target))

    def key(event):
        nonlocal top, section, perspective
        if event.key == " ":
            toggle(event)
        elif event.key == "t":
            top = not top
        elif event.key == "g":
            return change_panel("Thrust")
        elif event.key == "w" and wave_panels:
            return change_panel("Waves")
        elif event.key == "s":
            section = not section
        elif event.key == "p":
            perspective = not perspective
        elif event.key == "c":
            local = replay.archive.assessment["crossings"].get("local", {})
            times = [item["time_s"] for events in local.values() for item in events]
            if times:
                slider.set_val(min(times))
        redraw(slider.val)

    slider.on_changed(redraw)
    button.on_clicked(toggle)
    switch.on_clicked(lambda _: change_panel("Thrust"))
    if wave_panels:
        waves_button.on_clicked(lambda _: change_panel("Waves"))
    fig.canvas.mpl_connect("key_press_event", key)
    timer.add_callback(tick)
    timer.start()
    redraw(slider.val)
    plt.show()


if __name__ == "__main__":
    raise SystemExit(main())

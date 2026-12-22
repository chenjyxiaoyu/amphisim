"""Inspect and render synchronized frames using only a completed archive."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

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
        return ReplayFrame(float(time_s), p, q, rotation, hubs, self.ids, phase, index)

    def elevation(self, frame, xy):
        points = np.concatenate((xy, np.zeros((*xy.shape[:-1], 1))), axis=-1)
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


def draw(axes, replay, time_s, *, top=False, follow=True, hide_actual=False, section=False, perspective=True):
    frame = replay.frame(time_s)
    axes.clear()
    center = frame.position_m if follow else replay.history["position_world_m"].mean(axis=0)
    span = .55 if follow else max(.55, float(np.ptp(replay.history["position_world_m"], axis=0).max()) * .65)
    x, y = np.meshgrid(*(np.linspace(center[i] - span, center[i] + span, 29) for i in range(2)))
    if replay.archive.config["archive_kind"] != "dry_hover_core_v1":
        axes.plot_surface(x, y, replay.elevation(frame, np.stack((x, y), axis=-1)), color="steelblue", alpha=.45)
        if section:
            line = np.column_stack((x[0], np.full(x.shape[1], frame.position_m[1])))
            axes.plot(*line.T, replay.elevation(frame, line), color="navy", linewidth=2.5)
    position = frame.position_m
    path = replay.history["position_world_m"]
    if not hide_actual:
        axes.plot(*path.T, color="0.35", alpha=.65)
    for i, (hub, rotor) in enumerate(zip(frame.hubs_m, frame.rotor_ids, strict=True)):
        axes.plot(*np.vstack((position, hub)).T, color="0.2", linewidth=3)
        spin_axis = replay.axes[i]
        seed = np.eye(3)[np.argmin(abs(spin_axis))]
        u = np.cross(spin_axis, seed)
        u /= np.linalg.norm(u)
        v = np.cross(spin_axis, u)
        phase = frame.phase_rad[i]
        arm = frame.rotation @ (np.cos(phase) * u + np.sin(phase) * v)
        axes.plot(*np.vstack((hub - replay.radius * arm, hub + replay.radius * arm)).T, color=f"C{i}", linewidth=3)
        axes.text(*hub, rotor, color=f"C{i}")
    axes.set(xlim=(center[0]-span, center[0]+span), ylim=(center[1]-span, center[1]+span),
             zlim=(min(0., center[2])-span, max(0., center[2])+span),
             xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title=f"{time_s:.3f} s")
    axes.set_proj_type("persp" if perspective else "ortho")
    axes.view_init(90 if top else 25, -60)


def export_video(replay, path, *, fps=24, speed=1., views=False, hide_actual=False):
    import imageio_ffmpeg
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if type(fps) is not int or fps < 1 or not np.isfinite(speed) or speed <= 0:
        raise ValueError("fps and speed must be positive")
    figure = Figure(figsize=(10 if views else 6, 5), dpi=100)
    canvas = FigureCanvasAgg(figure)
    axes = [figure.add_subplot(1, 2 if views else 1, i + 1, projection="3d") for i in range(2 if views else 1)]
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


def _latest():
    candidates = sorted(Path("runs").rglob("config.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in candidates:
        try:
            open_archive(path.parent).require("replay")
        except ValueError:
            continue
        return path.parent
    raise ValueError("no complete replay-capable archive under runs")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--inspect-time", type=float)
    parser.add_argument("--export-mp4", type=Path)
    parser.add_argument("--export-views", action="store_true")
    parser.add_argument("--hide-actual", action="store_true")
    parser.add_argument("--plots-dir", type=Path)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--speed", type=float, default=1.)
    args = parser.parse_args(argv)
    try:
        directory = args.run_dir if args.run_dir is not None else _latest()
        if args.plots_dir is not None:
            from amphisim.visualization.plots import render_archive
            render_archive(directory, args.plots_dir)
        if args.plots_dir is not None and args.inspect_time is None and args.export_mp4 is None:
            return 0
        replay = Replay(directory)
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
    fig = plt.figure()
    axis = fig.add_subplot(projection="3d")
    slider = Slider(fig.add_axes((.2, .08, .68, .03)), "Time", replay.time[0],
                    max(replay.time[-1], replay.time[0] + 1e-9), valinit=replay.time[0])
    rate = Slider(fig.add_axes((.2, .035, .68, .03)), "Speed", .1, max(4., speed), valinit=speed)
    button = Button(fig.add_axes((.01, .06, .14, .055)), "Play/Pause")
    timer = fig.canvas.new_timer(interval=40)
    playing = False
    top, follow, section, perspective = False, True, False, True
    fig.suptitle("Space play/pause · C first crossing · T top · F follow · S section · P projection", fontsize=9)

    def redraw(value):
        draw(axis, replay, min(value, replay.time[-1]), top=top, follow=follow, hide_actual=hide_actual,
             section=section, perspective=perspective)
        fig.canvas.draw_idle()

    def toggle(_):
        nonlocal playing
        playing = not playing

    def tick():
        if playing:
            slider.set_val(min(replay.time[-1], slider.val + .04 * rate.val))

    def key(event):
        nonlocal top, follow, section, perspective
        if event.key == " ":
            toggle(event)
        elif event.key == "t":
            top = not top
        elif event.key == "f":
            follow = not follow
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
    fig.canvas.mpl_connect("key_press_event", key)
    timer.add_callback(tick)
    timer.start()
    redraw(slider.val)
    plt.show()


if __name__ == "__main__":
    raise SystemExit(main())

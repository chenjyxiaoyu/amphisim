"""One GUI-thread scheduler shared by the replay views."""


from .water import PLAY_POINTS, DETAIL_POINTS


class Playback:
    def __init__(self, clock, frame, update, slider, *, present=None):
        self.present = present
        self.current = None
        self.clock = clock
        self.frame = frame
        self.update = update
        self.slider = slider
        self.canvas = slider.ax.figure.canvas
        self.timer = self.canvas.new_timer()
        self.timer.add_callback(self.tick)
        self.displayed = clock.start
        self.closed = False
        self.dragging = self.resume = False
        self.pending = None
        slider.drawon = False
        self.connection = slider.on_changed(self._changed)

    def refresh(self):
        """Submit one frame synchronously, including the time readout."""
        if self.closed:
            return
        frame = self.frame(self.clock.target())
        self.current = frame
        self._set_time(frame.time_s)
        self.update(frame)
        if self.present is None:
            self.canvas.draw()
        else:
            self.present(fast=(self.clock.playing or self.dragging) and frame.time_s != self.clock.end)
        self.displayed = frame.time_s
        if self.displayed == self.clock.end:
            self.clock.pause(self.displayed)

    def _set_time(self, time_s):
        slider = self.slider
        events = slider.eventson
        try:
            slider.eventson = False
            slider.set_val(time_s)
        finally:
            slider.eventson = events

    def _schedule(self, *, in_timer=False):
        if self.closed or not self.clock.playing:
            self.timer.stop()
            return
        # TimerTk rearms itself after the callback with the current interval.
        # Starting it again inside the callback would leave a second Tk job.
        self.timer.interval = self.clock.delay_ms()
        if not in_timer:
            self.timer.start()

    def tick(self):
        if self.closed:
            return
        if self.pending is not None:
            self.clock.seek(self.pending)
            self.pending = None
        elif not self.clock.playing:
            self.timer.stop()
            return
        self.refresh()
        self._schedule(in_timer=True)

    def toggle(self, event=None):
        if self.closed or self.dragging:
            return
        if self.clock.playing:
            self.clock.pause(self.displayed)
            if self.present is not None:
                self.present(fast=False)
        else:
            if self.displayed == self.clock.end:
                self.seek(self.clock.start)
            self.clock.play()
        self._schedule()

    def seek(self, time_s):
        if self.closed:
            return
        self.timer.stop()
        self.pending = None
        playing = self.clock.playing
        self.clock.pause(time_s)
        if self.displayed != self.clock.target():
            self.refresh()
        elif self.present is not None:
            self._set_time(self.displayed)
            self.present(fast=False)
        elif self.slider.val != self.displayed:
            self._set_time(self.displayed)
            self.canvas.draw()
        if playing and self.displayed < self.clock.end:
            self.clock.play()
        self._schedule()

    def begin_drag(self):
        if not self.dragging:
            self.dragging = True
            self.resume = self.clock.playing
            self.clock.pause(self.displayed)
            self.timer.stop()

    def _changed(self, value):
        if self.slider.drag_active:
            self.begin_drag()
        if self.dragging:
            if self.pending is None:
                self.timer.interval = 1
                self.timer.start()
            self.pending = value
        else:
            self.seek(value)

    def end_drag(self, event=None):
        if self.dragging:
            self.dragging = False
            # Slider updates on motion, but a release may carry a newer coordinate.
            target = self.slider.val
            if event is not None:
                if event.inaxes is self.slider.ax and event.xdata is not None:
                    target = event.xdata
                else:
                    target = self.slider.ax.transData.inverted().transform((event.x, event.y))[0]
            self.seek(target)
            if self.resume and self.displayed < self.clock.end:
                self.toggle()

    def close(self, event=None):
        if not self.closed:
            self.closed = True
            self.timer.stop()
            self.timer.remove_callback(self.tick)
            self.slider.disconnect(self.connection)
            self.clock.pause(self.displayed)


class FrameCanvas:
    """One cached static background and one synchronous submission per pair."""

    def __init__(self, canvas):
        self.canvas = canvas
        self.artists = ()
        self.background = None
        self.connection = canvas.mpl_connect("draw_event", self._drawn)

    def invalidate(self):
        self.background = None

    def _paint(self):
        for artist in self.artists:
            self.canvas.figure.draw_artist(artist)

    def _drawn(self, event):
        # draw_event fires before the GUI backend presents the rendered buffer.
        if self.artists and not self.canvas.is_saving():
            self.background = self.canvas.copy_from_bbox(self.canvas.figure.bbox)
            self._paint()

    def submit(self, artists=()):
        if not self.canvas.supports_blit:
            artists = ()
        if artists != self.artists:
            for artist in self.artists:
                artist.set_animated(False)
            self.artists = artists
            for artist in artists:
                artist.set_animated(True)
            self.invalidate()
        if self.background is None:
            self.canvas.draw()
        else:
            self.canvas.restore_region(self.background)
            self._paint()
            self.canvas.blit(self.canvas.figure.bbox)

    def close(self):
        self.canvas.mpl_disconnect(self.connection)
        self.background = None
        self.artists = ()


class ReplayWindow:
    """The playback clock owns time. Both visible views consume its current frame."""

    def __init__(self, fig, replay, clock, hide_actual):
        from matplotlib.widgets import Button, Slider
        from .scene_axes import SceneAxes
        from .top_view import TopView

        self.figure = fig
        self.replay = replay
        self.clock = clock
        self.output = FrameCanvas(fig.canvas)
        self.failures = 0
        self.panel = "top"
        self.time = fig.suptitle("", y=.981, fontsize=13, color="#162c42", weight="bold")
        right = fig.add_axes((.555, .245, .405, .64))
        self.top = TopView(right, replay.bounds, replay.airframe, replay.history["position_world_m"],
                           hide_actual=hide_actual, water_center=replay.water_center,
                           water_range=replay.water_range, water_alpha=replay.water_alpha)
        left = fig.add_axes((.015, .21, .455, .68), projection="3d")
        self.scene = SceneAxes(left, replay, hide_actual=hide_actual)
        self.timeline = Slider(fig.add_axes((.09, .045, .82, .029)), "Time", clock.start,
                               max(clock.end, clock.start + 1e-9), valinit=clock.start, valfmt="%.3f s")
        self.rate = Slider(fig.add_axes((.65, .118, .25, .033)), "Speed", min(.1, clock.speed),
                           max(4., clock.speed), valinit=clock.speed, valfmt="%.2f×")
        play = Button(fig.add_axes((.06, .108, .13, .055)), "Play/Pause", color="#174766", hovercolor="#236489")
        play.label.set_color("white")
        self.widgets = [self.timeline, self.rate, play]
        self.views: dict = {"top": self.top}
        self.buttons = {}
        for target, key, x in (("thrust", "g", .21), ("waves", "w", .36)):
            if target == "waves" and not replay.has_water:
                continue
            button = Button(fig.add_axes((x, .108, .13, .055)), f"{target.title()} [{key.upper()}]",
                            color="#e9f2f8", hovercolor="#cde5f4")
            button.on_clicked(lambda _, k=key: self.switch(k))
            self.buttons[key] = (target, button)
            self.widgets.append(button)
        self.rotating = False
        self.player = Playback(clock, replay.frame, self._readout, self.timeline, present=self.present)
        self.rate.on_changed(clock.set_speed)
        play.on_clicked(self.player.toggle)
        self.connections = []
        canvas = fig.canvas
        if canvas.manager is not None and canvas.manager.key_press_handler_id is not None:
            canvas.mpl_disconnect(canvas.manager.key_press_handler_id)
        for name, handler in (("key_press_event", self.key), ("button_press_event", self.press),
                              ("button_release_event", self.release), ("resize_event", self.resize),
                              ("close_event", self.close)):
            self.connections.append(canvas.mpl_connect(name, handler))
        self.player.refresh()

    def _readout(self, frame):
        self.time.set_text(f"Time   {frame.time_s:.3f} s / {self.clock.end:.3f} s")

    def present(self, *, fast):
        import logging

        frame = self.player.current
        if frame is None:
            return
        try:
            self._render(frame, fast)
        except Exception as error:
            if not fast:
                raise
            self.failures += 1
            logging.getLogger(__name__).warning("Replay fallback #%d at %.6f s: %s",
                                                self.failures, frame.time_s, error)
            self.output.invalidate()
            self._render(frame, False)

    def _render(self, frame, fast):
        run = self.replay
        grid = run.display_grid(frame, PLAY_POINTS if fast else DETAIL_POINTS) if run.has_water else None
        left = self.scene.update(frame, grid, fast=fast)
        self.scene.axis.set_title("3D")
        if self.panel == "top":
            right = self.top.update(frame, grid, fast=fast)
        elif self.panel == "thrust":
            right = self.views["thrust"].update(frame)
        else:
            right = self.views["waves"].update(frame, fast=fast)
        self.output.submit((*left, *right, self.timeline.ax, self.time) if fast else ())

    def _analysis(self, target):
        from .replay_panels import ThrustView, WaveView

        fig = self.figure
        if target == "thrust":
            return ThrustView(fig.add_axes((.56, .245, .40, .64)), self.replay)
        layout = fig.add_gridspec(2, 1, left=.56, right=.96, top=.89, bottom=.245,
                                  height_ratios=(2.3, 1), hspace=.62)
        upper = layout[0].subgridspec(1, 2, width_ratios=(22, 1), wspace=.06)
        lower = layout[1].subgridspec(1, 2, wspace=.52)
        axes = [fig.add_subplot(cell) for cell in (upper[0], upper[1], lower[0], lower[1])]
        axes[0].set_anchor("C")
        # Keep the narrow colorbar beside the square image at different aspect ratios.
        axes[1].set_axes_locator(lambda ax, renderer: axes[0].get_position().translated(
            axes[0].get_position().width + .015, 0).shrunk(.055, 1))
        return WaveView(axes, self.replay)

    def switch(self, key):
        target, _ = self.buttons[key]
        if target not in self.views:
            self.views[target] = self._analysis(target)
        self.panel = "top" if self.panel == target else target
        for name, view in self.views.items():
            for axis in view.axes:
                axis.set_visible(name == self.panel)
        for k, (name, button) in self.buttons.items():
            label = "Top" if self.panel == name else name.title()
            button.label.set_text(f"{label} [{k.upper()}]")
        self.output.invalidate()
        self.present(fast=self.clock.playing)

    def key(self, event):
        from matplotlib.backend_bases import key_press_handler

        key = event.key
        if key == " ":
            return self.player.toggle()
        if key in self.buttons:
            return self.switch(key)
        if key in ("t", "w"):
            return
        if key == "c":
            first = self.replay.first_crossing()
            if first is not None:
                self.player.seek(first)
            return
        if key == "p":
            self.scene.perspective = not self.scene.perspective
        elif key == "s":
            if not self.replay.has_water:
                return
            self.scene.section = not self.scene.section
        else:
            return key_press_handler(event)
        self.output.invalidate()
        self.present(fast=self.clock.playing)

    def press(self, event):
        self.rotating = event.inaxes is self.scene.axis
        if self.timeline.drag_active:
            self.player.begin_drag()

    def release(self, event):
        if self.player.dragging:
            self.player.end_drag(event)
        elif self.rotating:
            self.rotating = False
            axis = self.scene.axis
            x, y, z = self.replay.bounds.T
            axis.set(xlim=x, ylim=y, zlim=z)
            self.output.invalidate()
            self.figure.canvas.draw_idle()

    def resize(self, event):
        self.output.invalidate()
        if self.panel == "top" and self.player.current is not None:
            self.top.axis.apply_aspect()
            self.top.layout(self.player.current)

    def close(self, event=None):
        self.player.close()
        self.output.close()
        for cid in self.connections:
            self.figure.canvas.mpl_disconnect(cid)
        for widget in self.widgets:
            widget.disconnect_events()


def show(replay, clock, hide_actual):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14.4, 8))
    manager = fig.canvas.manager
    if manager is not None:
        manager.set_window_title("AmphiSim · Replay")
        root = getattr(manager, "window", None)
        if root is not None and hasattr(root, "winfo_screenwidth"):
            manager.resize(min(1440, root.winfo_screenwidth()), min(800, root.winfo_screenheight() - 100))
    window = ReplayWindow(fig, replay, clock, hide_actual)
    plt.show()

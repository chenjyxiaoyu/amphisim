"""One GUI-thread scheduler shared by the replay views."""


class Playback:
    def __init__(self, clock, frame, update, slider):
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
        self.update(frame)
        self._set_time(frame.time_s)
        self.canvas.draw()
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


def show(replay, clock, hide_actual, draw_scene, draw_waves, draw_thrust):
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import key_press_handler
    from matplotlib.widgets import Button, Slider

    speed = clock.speed
    fig = plt.figure(figsize=(9, 7))
    fig.subplots_adjust(bottom=.21)
    panel = fig.add_subplot(111)
    axis = fig.add_subplot(projection="3d")
    slider = Slider(fig.add_axes((.2, .08, .68, .03)), "Time", replay.time[0],
                    max(replay.time[-1], replay.time[0] + 1e-9), valinit=replay.time[0])
    rate = Slider(fig.add_axes((.2, .035, .68, .03)), "Speed", min(.1, speed), max(4., speed), valinit=speed)
    button = Button(fig.add_axes((.01, .06, .14, .055)), "Play/Pause")
    switch = Button(fig.add_axes((.01, .125, .14, .05)), "Thrust [G]")
    waves_button = None
    wave_panels = []
    if replay.has_water:
        waves_button = Button(fig.add_axes((.17, .125, .14, .05)), "Waves [W]")
        wave_panels = [fig.add_axes(rect) for rect in (
            (.075, .29, .39, .53), (.48, .31, .014, .49),
            (.665, .64, .30, .21), (.665, .29, .30, .21))]
    top, section, perspective = False, False, True
    view = "3D"
    fig.suptitle("Space play/pause · C first crossing · T top · G thrust · S section · P projection", fontsize=9)

    def update(frame):
        panel.set_visible(view == "Thrust")
        axis.set_visible(view == "3D")
        for chart in wave_panels:
            chart.set_visible(view == "Waves")
        if view == "Waves":
            draw_waves(wave_panels, replay, frame)
        elif view == "Thrust":
            draw_thrust(panel, replay, frame)
        else:
            draw_scene(axis, replay, frame, top=top, hide_actual=hide_actual,
                       section=section, perspective=perspective)

    player = Playback(clock, replay.frame, update, slider)

    def change_panel(target):
        nonlocal view
        view = "3D" if view == target else target
        switch.label.set_text("3D [G]" if view == "Thrust" else "Thrust [G]")
        if waves_button is not None:
            waves_button.label.set_text("3D [W]" if view == "Waves" else "Waves [W]")
        player.refresh()

    def key(event):
        nonlocal top, section, perspective
        if event.key == " ":
            return player.toggle()
        if event.key == "g":
            return change_panel("Thrust")
        if event.key == "w" and wave_panels:
            return change_panel("Waves")
        if event.key == "c":
            first = replay.first_crossing()
            if first is not None:
                player.seek(first)
            return
        if event.key == "t":
            top = not top
        elif event.key == "s":
            if not wave_panels:
                return
            section = not section
        elif event.key == "p":
            perspective = not perspective
        else:
            return key_press_handler(event)
        player.refresh()

    def press(event):
        if slider.drag_active:
            player.begin_drag()

    widgets = [slider, rate, button, switch]
    rate.on_changed(clock.set_speed)
    button.on_clicked(player.toggle)
    switch.on_clicked(lambda _: change_panel("Thrust"))
    if waves_button is not None:
        widgets.append(waves_button)
        waves_button.on_clicked(lambda _: change_panel("Waves"))

    canvas = fig.canvas
    if canvas.manager is not None and canvas.manager.key_press_handler_id is not None:
        canvas.mpl_disconnect(canvas.manager.key_press_handler_id)
    connections = []

    def close(event):
        player.close()
        for cid in connections:
            canvas.mpl_disconnect(cid)
        for widget in widgets:
            widget.disconnect_events()

    for name, handler in (("key_press_event", key), ("button_press_event", press),
                          ("button_release_event", player.end_drag), ("close_event", close)):
        connections.append(canvas.mpl_connect(name, handler))
    player.refresh()
    plt.show()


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

"""Edit, validate and launch a single simulation from a desktop interface."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from multiprocessing import get_context
from queue import Empty

from amphisim.configuration import ScenarioResolver
from amphisim.simulation.batch import run_batch
from amphisim.simulation.build import prepare
from amphisim.simulation.job import execute
from amphisim.visualization.plots import render_hover


@dataclass(frozen=True, slots=True)
class RunOptions:
    scenario: str = "hover"
    output_dir: str | None = None
    overrides: dict | None = None
    config_overrides: str | None = None
    dt: float | None = None
    duration: float | None = None
    initial_yaw_deg: float | None = None


@dataclass(frozen=True, slots=True)
class BatchOptions:
    run: RunOptions
    seeds: tuple[int, ...]
    workers: int = 1
    resume: bool = False


def _run_background(options, root, stop, events):
    def progress(done, total):
        if done == 1 or done == total or done % max(1, total // 200) == 0:
            events.put((done, total))

    from time import monotonic

    deadline = 0.
    stopping = False

    def cancelled():
        nonlocal deadline, stopping
        now = monotonic()
        if not stopping and now >= deadline:
            deadline = now + .015
            stopping = stop.is_set()
        return stopping

    if isinstance(options, BatchOptions):
        run = options.run
        completed = 0

        def trial_progress(_):
            nonlocal completed
            completed += 1
            events.put((completed, len(options.seeds)))

        try:
            summary = run_batch(run.scenario, options.seeds, run.output_dir, resource_root=root,
                                workers=options.workers, resume=options.resume, overrides=run.overrides,
                                cancelled=cancelled, progress=trial_progress)
        except (ValueError, OSError) as error:
            return 2, {"error": str(error)}
        return 0, {**summary, "scenario": run.scenario, "output_dir": str(Path(run.output_dir).resolve()),
                   "status": "cancelled" if cancelled() else "complete"}
    return execute(options, resource_root=root, cancelled=cancelled, progress=progress, render=render_hover)


class RunSession:
    """Own one background run and expose committed progress to the UI."""

    def __init__(self, root):
        self.root = Path(root)
        context = get_context("spawn")
        self._manager = context.Manager()
        self._executor = ProcessPoolExecutor(max_workers=1, mp_context=context)
        self.events = self._manager.Queue()
        self._stop = self._manager.Event()
        self.future = None

    @property
    def active(self):
        return self.future is not None and not self.future.done()

    def start(self, options):
        from copy import deepcopy

        if self.active:
            raise ValueError("a simulation is already running")
        self.events = self._manager.Queue()
        self._stop = self._manager.Event()
        self.future = self._executor.submit(_run_background, deepcopy(options), self.root, self._stop, self.events)
        return self.future

    def cancel(self):
        self._stop.set()

    def close(self):
        self.cancel()
        self._executor.shutdown()
        self._manager.shutdown()


def main():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = Path(__file__).resolve().parents[1]
    session = RunSession(root)
    window = tk.Tk()
    window.title("Amphisim")
    window.columnconfigure(1, weight=1)
    window.rowconfigure(3, weight=1)
    scenario = tk.StringVar(value="hover")
    directory = tk.StringVar()
    status = tk.StringVar(value="Ready")
    seeds = tk.StringVar()
    workers = tk.IntVar(value=1)
    resume = tk.BooleanVar()
    completed = None

    ttk.Label(window, text="Scenario").grid(row=0, column=0, sticky="w")
    ttk.Combobox(window, state="readonly", textvariable=scenario,
                 values=sorted(p.stem for p in (root / "configs/scenarios").glob("*.json"))).grid(row=0, column=1, sticky="ew")
    ttk.Label(window, text="Output directory").grid(row=1, column=0, sticky="w")
    ttk.Entry(window, textvariable=directory, width=52).grid(row=1, column=1, sticky="ew")

    def browse():
        selected = filedialog.askdirectory()
        if selected:
            directory.set(selected)

    ttk.Button(window, text="Browse", command=browse).grid(row=1, column=2)
    ttk.Label(window, text="JSON overrides").grid(row=2, column=0, sticky="w")
    edit = tk.Text(window, height=12, width=62)
    edit.insert("1.0", "{}")
    edit.grid(row=3, column=0, columnspan=3, sticky="nsew")
    ttk.Label(window, text="Batch seeds (space-separated)").grid(row=7, column=0, sticky="w")
    ttk.Entry(window, textvariable=seeds).grid(row=7, column=1, sticky="ew")
    ttk.Spinbox(window, from_=1, to=64, textvariable=workers, width=5).grid(row=7, column=2)
    ttk.Checkbutton(window, text="Resume batch", variable=resume).grid(row=8, column=0, sticky="w")
    bar = ttk.Progressbar(window)
    bar.grid(row=5, column=0, columnspan=3, sticky="ew")
    ttk.Label(window, textvariable=status, wraplength=600).grid(row=6, column=0, columnspan=3, sticky="w")

    def options():
        patch = json.loads(edit.get("1.0", "end"))
        if not isinstance(patch, dict):
            raise ValueError("config overrides must be a JSON object")
        return RunOptions(scenario.get(), directory.get() or None, patch)

    def preview():
        try:
            current = options()
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure
            import numpy as np

            config = ScenarioResolver(root).resolve(current.scenario, overrides=current.overrides)
            snapshot = config.snapshot()
            model = prepare(config, root)
            popup = tk.Toplevel(window)
            popup.title(f"{current.scenario} resolved configuration and reference")
            text = tk.Text(popup, width=88, height=30)
            text.pack(fill="both", expand=True)
            text.insert("1.0", json.dumps(snapshot, indent=2, ensure_ascii=False))
            text.configure(state="disabled")
            if model.reference is not None:
                times = np.linspace(0, model.clock.time_s(model.clock.intervals), 151)
                points = np.array([model.reference(t).position_W for t in times])
                figure = Figure(figsize=(7, 2.5), layout="constrained")
                axis = figure.add_subplot()
                axis.plot(times, points, label=("X", "Y", "Z"))
                axis.set(xlabel="Time (s)", ylabel="Reference (m)")
                axis.legend()
                canvas = FigureCanvasTkAgg(figure, master=popup)
                canvas.draw()
                canvas.get_tk_widget().pack(fill="both", expand=True)
        except (ValueError, OSError) as error:
            messagebox.showerror("Configuration", str(error))

    def poll():
        nonlocal completed
        while True:
            try:
                done, total = session.events.get_nowait()
            except Empty:
                break
            bar.configure(value=done, maximum=total)
            status.set(f"Committed progress {done} / {total}")
        if session.active:
            window.after(50, poll)
            return
        try:
            _, report = session.future.result()
            completed = report
            status.set(report.get("error") or f"{report['scenario']} · {report['status']} · {report['output_dir']}")
        except Exception as error:
            status.set(str(error))
        start.configure(state="normal")

    def run():
        try:
            current = options()
            if seeds.get().strip():
                if current.output_dir is None:
                    raise ValueError("an output directory is required for batch runs")
                current = BatchOptions(current, tuple(map(int, seeds.get().split())), workers.get(), resume.get())
            session.start(current)
        except (ValueError, tk.TclError) as error:
            messagebox.showerror("Configuration", str(error))
            return
        bar.configure(value=0)
        start.configure(state="disabled")
        status.set("Starting")
        window.after(50, poll)

    start = ttk.Button(window, text="Run", command=run)
    start.grid(row=4, column=0)
    ttk.Button(window, text="Preview", command=preview).grid(row=4, column=1)
    ttk.Button(window, text="Cancel", command=session.cancel).grid(row=4, column=2)

    def show_result():
        if completed is None or not completed.get("output_dir"):
            return
        popup = tk.Toplevel(window)
        popup.title("Result diagnostics")
        text = tk.Text(popup, width=88, height=30)
        text.pack(fill="both", expand=True)
        domains = completed.get("domains", {})
        unknown = [name for name, domain in domains.items() if domain["all_rotors"]["status"] == "unknown"]
        if unknown:
            text.insert("end", "适用域未知 " + "、".join(unknown) + "\n\n")
        text.insert("end", json.dumps(completed, indent=2, ensure_ascii=False))
        text.configure(state="disabled")

    def replay_result():
        if completed is None or not completed.get("output_dir"):
            return
        from amphisim.visualization.replay import Replay, play

        try:
            play(Replay(completed["output_dir"]), 1., False)
        except (ValueError, OSError) as error:
            messagebox.showerror("Replay", str(error))

    ttk.Button(window, text="Results", command=show_result).grid(row=8, column=1)
    ttk.Button(window, text="Replay", command=replay_result).grid(row=8, column=2)

    def close():
        session.cancel()
        if session.active:
            window.after(50, close)
        else:
            session.close()
            window.destroy()

    window.protocol("WM_DELETE_WINDOW", close)
    window.mainloop()


if __name__ == "__main__":
    main()

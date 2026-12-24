"""Replay geometric crossings on a single recorded path."""

from collections import Counter
from dataclasses import asdict
import json

import numpy as np

from amphisim.environment.spectrum import Components
from amphisim.results.crossing import detect_crossings
from amphisim.validation.convergence import metrics
from amphisim.validation.optimization import differences
from amphisim.results.six_dof import json_ready


def replay(t, heights, ids, surface):
    samples = np.arange(len(t))
    result = {}
    for mode, indices in (("native", samples), ("even", samples[::2]), ("odd", samples[1::2])):
        rows = []
        counts = Counter()
        events = detect_crossings(t[indices], heights[indices], ids)
        for event in events:
            j = ids.index(event.rotor_id)
            # A zero plateau is bracketed by the two nonzero samples.
            nonzero = indices[heights[indices, j] != 0]
            right = np.searchsorted(t[nonzero], event.time_s)
            if right < len(nonzero) and t[nonzero[right]] == event.time_s:
                if (heights[nonzero[right], j] > 0) != (event.direction == "exit"):
                    right += 1
            pair = nonzero[right-1:right+1]
            key = event.rotor_id, event.direction
            counts[key] += 1
            rows.append({**asdict(event), "surface": surface, "occurrence": counts[key],
                         "indices": pair.tolist(), "times_s": t[pair].tolist(),
                         "clearances_m": heights[pair, j].tolist()})
        result[mode] = rows
    return result


def event_key(row):
    return row["rotor_id"], row["surface"], row["direction"], row["occurrence"]


def sampling_table(events):
    by_mode = {mode: {event_key(row): row for row in rows} for mode, rows in events.items()}
    table = []
    for key in sorted(set().union(*by_mode.values())):
        row = {"key": key}
        native = by_mode["native"].get(key)
        for mode, mapping in by_mode.items():
            event = mapping.get(key)
            row[mode] = None if event is None else {
                "indices": event["indices"], "time_s": event["time_s"],
                "shift_s": None if native is None else event["time_s"] - native["time_s"]}
        table.append(row)
    return table


def read_run(directory):
    report = json.loads((directory / "report.json").read_text())
    if report["status"] != "complete":
        raise ValueError(f"incomplete run: {directory}")
    with np.load(directory / "history.npz", allow_pickle=False) as archive:
        h = dict(archive)
    settings = report["settings"]
    t = h["t"]
    if not np.array_equal(t, np.arange(round(10/settings["dt_s"])+1)*settings["dt_s"]):
        raise ValueError("unexpected native clock")
    for flag, period in (("control_updated", .002), ("wake_updated", .01)):
        if not np.array_equal(t[h[flag]], np.arange(round(10/period)+1)*period):
            raise ValueError(f"unexpected {flag} clock")
    wave = Components.from_fixed(settings["waves"])
    hubs = h["rotor_position_world_m"]
    phase = (t[:, None, None]*wave.omega_radps + wave.phase_rad
             - hubs[:, :, :2] @ wave.wavevector_radpm.T)
    eta = (np.sin(phase)*wave.amplitude_m).sum(axis=-1)
    error = np.max(abs(eta - h["eta_background_m"]))
    if not error <= 1e-12:
        raise ValueError(f"background reconstruction discrepancy {error} m")
    ids = tuple(report["rotor_ids"])
    crossings = {}
    sampling = {}
    for surface in ("background", "local"):
        height = h[f"height_{surface}_m"]
        if not np.allclose(hubs[:, :, 2] - h[f"eta_{surface}_m"], height, rtol=0, atol=1e-12):
            raise ValueError(f"inconsistent {surface} clearance")
        events = replay(t, height, ids, surface)
        sampling[surface] = {"events": events, "comparison": sampling_table(events)}
        crossings[surface] = {rotor: [] for rotor in ids}
        for event in events["native"]:
            crossings[surface][event["rotor_id"]].append(
                {k: event[k] for k in ("rotor_id", "direction", "time_s", "occurrence")})
    recovered = metrics(h, {"crossings": crossings}, ids, "exit")
    changes = differences(report["metrics"], json_ready(recovered))
    if changes:
        raise ValueError(f"readback differs at {list(changes)}")
    return h, report, {"background_error_m": error, "surfaces": sampling,
                       "resolution_s": settings["dt_s"],
                       "limit": "Excursions between native samples may be invisible."}

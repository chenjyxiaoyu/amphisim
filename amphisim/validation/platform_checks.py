"""Offline platform studies. SI unless a column specifies otherwise."""
import csv
import os
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("runs/shallow-recovery")


def output(number):
    path = ROOT/os.environ.get("AMPHISIM_BATCH","platform-v2")/f"R{number:02}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def native(path, fields=None):
    trial = json.loads((path/"trial.json").read_text())
    with (path/"native.npz").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != trial["native"]:
            raise ValueError(path)
        stream.seek(0)
        with np.load(stream) as data:
            return trial["manifest"], {k:data[k] for k in fields or data.files if k in data}


def windows(mask):
    edges = np.diff(np.r_[0, np.asarray(mask, int), 0])
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True))


def inflow(relative, axis, rpm, diameter):
    axial = np.sum(relative * np.asarray(axis), axis=-1)
    j = np.divide(axial, rpm * diameter / 60, out=np.full(axial.shape, np.nan), where=rpm != 0)
    return j, np.linalg.norm(relative - axial[..., None]*axis, axis=-1)


def passages(time, rpm, blades):
    return float(np.diff(time) @ ((np.asarray(rpm[:-1])+rpm[1:]) * (blades/120)))

def baseline(scene,seed,drive="nominal"):
    candidates = list((ROOT/"R05").glob(f"{scene}-{seed}-hub_curve-load_aware-{drive}-0-1000-1--1.0-0.01-True"))
    if len(candidates)!=1:
        raise ValueError(f"expected one R05 baseline: {scene}/{seed}/{drive}")
    return candidates[0]

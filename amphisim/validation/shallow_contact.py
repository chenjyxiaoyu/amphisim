"""S05 prescribed-motion and archived shallow disk load comparisons."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from amphisim.core.frames import rotation_WB
from amphisim.propeller.contact_release import release_limit
from amphisim.propeller.disk import DiskGrid
from amphisim.propeller.disk_shallow import advance_weights, targets
from amphisim.validation.contact_baseline import sha256
from amphisim.validation.contact_boundary import confirm, load, protocol, trajectory
from amphisim.validation.contact_inputs import nominal_plant
from amphisim.validation.paired_trials import write


def quadrature(grid, distribution):
    if distribution == "radial":
        return grid.load_weights
    if distribution == "area":
        return np.full_like(grid.load_weights, 1. / grid.offset_B.shape[1])
    raise ValueError("invalid distribution")


def history_weights(clearance, grid, band, radius, gravity, dt, *, distribution="radial",
                    depth_ratio=1., exponent=1., shallow=.01, scale=1.):
    target, floor, cap = targets(clearance, quadrature(grid, distribution), band,
                                 radius * np.asarray(depth_ratio), exponent, shallow)
    if np.any((target < floor) | (target > cap)):
        raise ValueError("target exceeds bounds")
    if scale == 0.:
        return target
    used = np.empty_like(target)
    state = None
    for i, (a, lo, hi) in enumerate(zip(target, floor, cap, strict=True)):
        used[i], candidate = advance_weights(a, lo, hi, state, dt=dt, radius=radius,
                                              gravity=gravity, scale=scale)
        if i + 1 < len(target):
            state = candidate
    if np.any(used < floor) or np.any(used > cap):
        raise ValueError("adopted load exceeds bounds")
    return used


def stats(t, w, contrast):
    load = w * contrast
    speed = .5 * (w[:-1] + w[1:]) * np.diff(contrast, axis=0)
    weight = .5 * (contrast[:-1] + contrast[1:]) * np.diff(w, axis=0)
    np.testing.assert_allclose(speed + weight, np.diff(load, axis=0), atol=1e-12, rtol=1e-12)
    i = np.argmax(load, axis=0)
    return dict(peak=load.max(axis=0), peak_s=t[i],
                impulse=np.einsum("n,nrc->rc", np.diff(t), load[:-1]),
                abs_speed_contribution=np.abs(speed).sum(axis=0),
                abs_weight_contribution=np.abs(weight).sum(axis=0))


def run(source, replay, release, fr, output):
    h, trial = load(source, replay, "H15")
    for path in (release, fr):
        if read_digest(path, source) is False:
            raise ValueError(f"predecessor evidence differs: {path}")
    model = nominal_plant(Path.cwd())
    t, hub, r, g, band, dt, scale, _, contrast = protocol(h, trial, model)
    grid = model.wet_step.grid
    points = h["disk_point_clearance_m"]
    gate = release_limit(points.min(axis=-1), band)
    curve = model.wet_step.curve
    exit_edge, _, _ = curve.target(hub - h["vortex_reference_depth_m"], h["wet_reference_rpm"],
                                   radius_m=r, gravity_mps2=g, band_m=band, strategy="edge")
    original = h["weight_target"]
    edge = np.where((h["regime"] == 3)[..., None], exit_edge, original)
    rotors = trial["rotor_ids"]
    rows = []

    def record(case, time, weights, d, factors=None):
        result = stats(time, weights, d)
        for j, rotor in enumerate(rotors):
            for k, channel in enumerate(("T", "Q")):
                rows.append(dict(case=case, factors=factors or "", rotor=rotor, channel=channel,
                                 **{key: value[j,k] for key, value in result.items()}))
        return result

    for strategy, target in (("linear", original), ("edge", edge)):
        for policy, limit in (("W", np.ones_like(gate)), ("bounded_W", gate)):
            used, _ = trajectory(target, hub, r, g, dt, scale, limit)
            if policy == "W" and strategy == "linear":
                confirm(used, h["weight_used"], "original W", t, rotors)
            record(f"{policy}_{strategy}", t, used, contrast)

    nominal = None
    scans = []
    for distribution in ("area", "radial"):
        for settings in ({}, {"depth_ratio": .5}, {"depth_ratio": 1.5}, {"exponent": 2.},
                         {"shallow": 0.}, {"shallow": .1}, {"depth_ratio": [1., .5]},
                         {"exponent": [1., 2.]}, {"shallow": [.01, .1]}):
            for memory in (0., .5, 1., 2.):
                used = history_weights(points, grid, band, r, g, dt,
                                       distribution=distribution, scale=memory, **settings)
                assert not used[points.min(axis=-1) >= band].any()
                result = record("disk_shallow", t, used, contrast, repr((distribution, settings, memory)))
                scans.append(result["peak"])
                if distribution == "radial" and not settings and memory == 1.:
                    nominal = used
        pressure = history_weights(points, grid, band, r, g, dt,
                                   distribution=distribution, scale=0., shallow=1.)
        record("pure_wetting_pressure", t, pressure, contrast, distribution)

    rotations = np.stack([rotation_WB(q) for q in h["quaternion_wxyz"]])
    positions = h["rotor_position_world_m"][:, :, None] + np.einsum("nij,rpj->nrpi", rotations, grid.offset_B)
    # The vortex is a depression added after the wake layer, with unchanged archived centers.
    from amphisim.environment.wake_grid import depression
    for label, fixture in (("frozen_flat_surface", positions[..., 2]),):
        record(label, t, history_weights(fixture, grid, band, r, g, dt), contrast)
    vortex = np.stack([depression(positions[i].reshape(-1,3), h["rotor_position_world_m"][i,:,:2],
                                 np.zeros((4,2)), .5*r, 0, h["vortex_depth_m"][i], np.zeros(4))[0]
                       for i in range(len(t))]).reshape(points.shape)
    record("vortex_off_frozen_wake", t, history_weights(points + vortex, grid, band, r, g, dt), contrast)

    variants = [(4,12,0.,.005), (8,24,0.,.005), (16,48,0.,.005),
                (4,12,np.pi/12,.005), (4,12,0.,.0025), (4,12,0.,.01)]
    for angle in (0., -.23, .23):
        for velocity in (-.25, .25):
            for rings, sectors, phase, soft in variants:
                sampled = DiskGrid.build(grid.axis_B, r, model.propeller_map.params.hubR,
                                         rings=rings, sectors=sectors)
                point_x = sampled.offset_B[...,0]*np.cos(phase) - sampled.offset_B[...,1]*np.sin(phase)
                time = np.arange(1601)*dt
                sweep = abs(velocity)*time[-1]/2
                height = np.sign(velocity)*(-sweep + 2*sweep*time/time[-1])
                clearance = height[:,None,None] + point_x*np.sin(angle)
                used = history_weights(clearance, sampled, soft, r, g, dt)
                deep = clearance.max(axis=-1) <= -r
                dry = clearance.min(axis=-1) >= soft
                np.testing.assert_array_equal(used[deep], 1.)
                np.testing.assert_array_equal(used[dry], 0.)
                for rpm in (120, 1500, 3000, 5000, "history"):
                    d = contrast[3400:5001] if rpm == "history" else np.broadcast_to(
                        static_contrast(model, np.full(4, rpm)), used.shape)
                    record("prescribed_plane", time, used, d, repr((angle, velocity, rings, sectors, phase, soft, rpm)))
    np.testing.assert_array_equal(static_contrast(model, np.zeros(4)), 0.)
    difference = np.abs((nominal - h["weight_used"])*contrast)
    nonzero = np.where(difference > 1e-12, difference, np.inf)
    i, j, k = np.unravel_index(np.argmin(nonzero), difference.shape)
    output.mkdir(parents=True)
    with (output / "target-matrix.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    write(output / "bounds.json", dict(passed=True, rows=len(rows), command=sys.argv,
          model_digest=model.model_digest, replay_sha256=sha256(replay/"replay.json"),
          source_sha256=sha256(source/"peaks.json"), matrix_sha256=sha256(output/"target-matrix.csv"),
          release_sha256=sha256(release), fr_sha256=sha256(fr), assumptions="fixed kinematics, candidate unloaded by depth only",
          sensitivity_peak_min=np.min(scans,axis=0), sensitivity_peak_max=np.max(scans,axis=0),
          smallest_difference=dict(t_s=t[i], rotor=rotors[j], channel=("T","Q")[k], difference=difference[i,j,k])))


def read_digest(path, source):
    from amphisim.validation.contact_control import read_json
    return read_json(path)["audit_sha256"] == sha256(source/"peaks.json")


def static_contrast(model, rpm):
    air = model.propeller_map.lookup(rpm, "air")
    water = model.propeller_map.lookup(rpm, "water")
    return np.stack((water.T_N-air.T_N, water.Q_Nm-air.Q_Nm), axis=-1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "replay", "release", "fr", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))

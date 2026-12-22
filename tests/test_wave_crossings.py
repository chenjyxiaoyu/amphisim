from dataclasses import replace
from itertools import product
import json
from math import tau
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.core.types import BodyState
from amphisim.hydrodynamics.added_inertia import Sectional
from amphisim.hydrodynamics.buoyancy import WetGeometry
from amphisim.hydrodynamics.hull_film import RetainedWater
from amphisim.hydrodynamics.hull_loads import distributed_pressure
from amphisim.propeller.blade_film import BladeFilm, evaluate as evaluate_film
from amphisim.simulation.build import prepare
from amphisim.simulation.initialize import initialize
from amphisim.simulation.run import simulate
from amphisim.simulation.step import Workspace, step
from amphisim.six_dof import checkpoint_snapshot, load_checkpoint, main
from amphisim.results.reader import open_wake_grid
from amphisim.vehicle.geometry import DisplacementGeometry

ROOT = Path(__file__).resolve().parents[1]
DT = .001


def build(scenario, **overrides):
    cfg = ScenarioResolver(ROOT).resolve(scenario, overrides=overrides)
    return prepare(cfg, ROOT, fixed_duty=True)


def prescribe(model, heights, rpm):
    """Force shared world motion and shaft speed while advancing each model's own memory."""
    state, _ = initialize(model)
    space = Workspace()
    samples = []
    for i, z in enumerate(heights):
        velocity_z = 0 if i == 0 else (z - heights[i-1])/DT
        state = replace(state, body=BodyState([.00013*i, 0., z], [.13, 0., velocity_z],
                                              [1., 0., 0., 0.], [0., 0., 0.]),
                        shaft_speed_radps=np.full(4, rpm * tau/60))
        view, state = step(model, state, None, space, advance=True)
        samples.append(view)
    return samples


class WaveCrossingTests(unittest.TestCase):
    def test_static_and_spectral_models_at_same_motion(self):
        heights = np.linspace(-.19, -.04, 21)
        a = prescribe(build("still_exit"), heights, 500)
        model = build("spectrum_exit")
        self.assertEqual(model.manifest()["background_wave"]["source"], "data/spectrum_48_seed15.json")
        b = prescribe(model, heights, 500)
        self.assertFalse(np.allclose([s.loads.force_W for s in a], [s.loads.force_W for s in b]))
        wet = b[0].wet_diagnostics.water
        np.testing.assert_array_equal(wet.background, wet.local)
        center = model.wet_step.water.surface.sample(b[0].current.body.position_W, 0)
        pressure = b[0].loads.terms[2]
        f = pressure.force_W[pressure.ids.index("incident.central")]
        np.testing.assert_allclose(f, 1.19 * center.acceleration_W, atol=2e-12)

    def test_dynamic_midframe_restart_is_exact(self):
        model = build("dynamic_wake_exit", timing={"duration_s": .029},
                      reference={"reference_start_s": 0., "reference_duration_s": .02, "initial_z_m": -.015},
                      model_versions={"wake_period_s": .005})
        marks = {}
        def save(checkpoint):
            if checkpoint.state.step in (4, 5, 7):
                marks[checkpoint.state.step] = checkpoint
        result = simulate(model, on_checkpoint=save)
        self.assertEqual(result.status, "complete")
        frame = result.history["wake_frame_step"]
        np.testing.assert_array_equal(frame, np.arange(30)//5*5)
        self.assertEqual(result.final_state.medium.frame.step, 25)
        self.assertGreater(np.linalg.norm(marks[7].state.medium.frame.eta_m), 0)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            for k, checkpoint in marks.items():
                path.write_text(json.dumps(checkpoint_snapshot(checkpoint)))
                restarted = simulate(model, resume=load_checkpoint(path))
                self.assertEqual(restarted.status, "complete")
                for name, values in result.history.arrays.items():
                    np.testing.assert_array_equal(values[k:], restarted.history[name], err_msg=name)

    def test_cli_publishes_dynamic_grid_and_mapping(self):
        from contextlib import redirect_stdout
        from io import StringIO

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            overrides = root / "overrides.json"
            overrides.write_text(json.dumps({
                "timing": {"duration_s": .017}, "recording": {"plots": False},
                "reference": {"initial_z_m": -.015, "reference_start_s": 0., "reference_duration_s": .01},
                "model_versions": {"wake_period_s": .005},
            }))
            output = root / "archive"
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["--scenario", "dynamic_wake_exit", "--config-overrides", str(overrides),
                                       "--output-dir", str(output)]), 1)
            frames = open_wake_grid(output)
            np.testing.assert_array_equal(frames["sample_frame"], np.arange(18)//5)
            np.testing.assert_array_equal(frames["time_s"], np.arange(4)*.005)
            np.testing.assert_array_equal(frames["height_m"][0], 0.)
            self.assertGreater(np.linalg.norm(frames["rate_mps"][-1]), 0.)

    def test_wet_center_pressure_and_sectional_inertia(self):
        wet = WetGeometry(np.array([1., .5]), np.array([.001, .0005]), np.zeros(2),
                          np.array([[.2, 0, 0], [0, .3, 0]]), np.ones(2, dtype=bool))
        a = np.array([[0., 0., 3.], [0., 0., 2.]])
        term = distributed_pressure(wet, ("hull", "arm"), np.eye(3), a, 1000)
        np.testing.assert_allclose(term.force_W, [[0, 0, 3], [0, 0, 1]])
        np.testing.assert_allclose(term.moment_B, [[0, -.6, 0], [.3, 0, 0]])
        radius = .1
        volume = 4*np.pi*radius**3/3
        geometry = DisplacementGeometry(("sphere",), np.zeros((1, 3)), np.array([volume]),
                                        np.eye(3)[None]*radius**2)
        section = Sectional.build(geometry, 1000., .02, 1., 1., "ellipsoid")
        np.testing.assert_allclose(section.mass_B[0], .5*1000*volume*np.eye(3), atol=1e-13)
        np.testing.assert_array_equal(section.inertia_B, 0)
        sphere = WetGeometry(np.array([.5]), np.array([volume/2]), np.zeros(1), np.zeros((1, 3)),
                             np.ones(1, dtype=bool))
        args = (sphere, geometry.section_ids, np.eye(3), np.array([0., 0., -.2]), np.zeros(3),
                np.zeros((1, 3)), np.zeros((1, 3)), np.array([.4]), .01)
        inertia_only, terms_inertia = section.evaluate(*args, growth_scale=0.)
        growth_only, terms_growth = replace(section, mass_scale=0.).evaluate(*args, growth_scale=1.)
        combined, terms_both = section.evaluate(*args)
        np.testing.assert_array_equal(growth_only, 0.)
        np.testing.assert_array_equal(inertia_only, combined)
        i = terms_both.ids.index("transport.sectional.sphere")
        expected = .5*1000*volume*(.5-.4)/.01*.2
        self.assertAlmostEqual(terms_both.force_W[i, 2], expected)
        self.assertAlmostEqual(terms_growth.force_W[i, 2], expected)
        self.assertEqual(terms_inertia.force_W[i, 2], 0.)
        heights = np.linspace(-.19, -.03, 21)
        central = prescribe(build("distributed_wave_exit"), heights, 500)
        sectional = prescribe(build("sectional_exit"), heights, 500)
        for before, after in zip(central, sectional, strict=True):
            np.testing.assert_allclose(after.loads.extra_inertia, after.loads.extra_inertia.T, atol=1e-14)
            self.assertGreaterEqual(np.linalg.eigvalsh(after.loads.extra_inertia)[0], -1e-13)
            self.assertGreater(np.linalg.eigvalsh(after.body_solution.effective_inertia)[0], 0)
            terms = {name: adopted for batch in after.loads.terms for name, adopted in zip(batch.ids, batch.adopted)}
            self.assertFalse(any(terms[name] for name in ("drag.water", "excitation.central", "transport.central")))
            np.testing.assert_allclose(before.loads.terms[3].force_W, after.loads.terms[3].force_W)
            solution = after.body_solution
            np.testing.assert_allclose(solution.effective_inertia @ np.r_[solution.acceleration_W,
                                       solution.angular_acceleration_B], solution.equation_rhs, atol=1e-11)

    def test_incident_switch_and_hull_film_share_the_same_wet_geometry(self):
        heights = np.linspace(-.19, .03, 60)
        base = prescribe(build("dynamic_wake_exit"), heights, 500)
        distributed = prescribe(build("distributed_wave_exit"), heights, 500)
        retained = prescribe(build("hull_film_exit"), heights, 500)

        def terms(view):
            return {name: (adopted, force, moment) for batch in view.loads.terms
                    for name, adopted, force, moment in zip(batch.ids, batch.adopted, batch.force_W, batch.moment_B)}

        for a, b, c in zip(base, distributed, retained, strict=True):
            ta, tb, tc = terms(a), terms(b), terms(c)
            np.testing.assert_array_equal(a.wet_diagnostics.water.local, b.wet_diagnostics.water.local)
            self.assertTrue(ta["incident.central"][0])
            self.assertFalse(tb["incident.central"][0])
            np.testing.assert_array_equal(ta["excitation.central"][1], tb["excitation.central"][1])
            incident = [row for name, row in tb.items() if name.startswith("incident.distributed.") and row[0]]
            np.testing.assert_allclose(b.loads.force_W - a.loads.force_W,
                                       sum((v[1] for v in incident), np.zeros(3)) - ta["incident.central"][1],
                                       atol=3e-14)
            self.assertTrue(tb["hull_film.empirical"][0])
            self.assertFalse(tc["hull_film.empirical"][0])
            wet_mass = c.wet_diagnostics.water.carried_mass
            np.testing.assert_allclose(c.loads.extra_inertia - b.loads.extra_inertia,
                                       np.diag([wet_mass]*3 + [0.]*3), atol=1e-14)
        self.assertGreater(max(sample.wet_diagnostics.water.carried_mass for sample in retained), 0.)

    def test_retained_mass_balance_and_reimmersion(self):
        film = RetainedWater(np.array([.1]), .001, .25, 1000., 9.8)
        arm = np.array([[.2, 0., 0.]])
        args = (DT, ("hull",), arm, np.eye(3))
        mass, pickup, _ = film.evaluate(np.array([.5]), None, None, np.array([.3]), *args)
        np.testing.assert_array_equal([mass, pickup], 0)
        mass, pickup, terms = film.evaluate(np.array([0.]), np.array([.5]), mass, np.array([.3]), *args)
        self.assertAlmostEqual(pickup[0], .05)
        self.assertAlmostEqual(terms.force_W[0, 2], -mass[0]*9.8 - 15)
        self.assertAlmostEqual(terms.moment_B[0, 1], -.2*terms.force_W[0, 2])
        drained, none, _ = film.evaluate(np.array([0.]), np.array([0.]), mass, np.array([0.]), *args)
        self.assertAlmostEqual(drained[0], mass[0]*np.exp(-DT/.25))
        self.assertEqual(none[0], 0)
        submerged, none, _ = film.evaluate(np.array([1.]), np.array([0.]), drained, np.array([-.3]), *args)
        np.testing.assert_array_equal([submerged, none], 0)

    def test_vortex_only_perturbs_local_and_memory_is_causal(self):
        heights = np.r_[np.full(55, -.19), np.linspace(-.19, -.02, 130)]
        settings = [{"wake_model": wake, "rotor_vortex": vortex, "rotor_memory_scale": memory}
                    for wake, vortex, memory in product(("off", "dynamic"), (False, True), (0., 1.))]
        runs = [prescribe(build("coupled_exit", **opts), heights, 450) for opts in settings]
        for i in (0, 1):
            np.testing.assert_array_equal([v.propeller.T_N for v in runs[i]],
                                          [v.propeller.T_N for v in runs[i+2]])
        wave = runs[-1]
        no_vortex = runs[-3]
        j = next(i for i, value in enumerate(wave) if value.current.medium.vortex_depth.max() > 0)
        a, b = wave[j], no_vortex[j]
        np.testing.assert_array_equal(a.wet_diagnostics.water.detection, b.wet_diagnostics.water.detection)
        self.assertGreater(np.max(abs(a.wet_diagnostics.water.local - b.wet_diagnostics.water.local)), 0)
        np.testing.assert_array_equal(a.current.medium.weights, wave[j-1].propeller.next_weight)
        np.testing.assert_array_equal(a.current.medium.vortex_depth,
                                      wave[j-1].wet_diagnostics.water.next_medium.vortex_depth)
        self.assertGreater(np.max(abs(np.array([s.propeller.T_N for s in wave])
                                      - np.array([s.propeller.T_N for s in no_vortex]))), 0)

    def test_blade_film_initial_condition_and_independent_channels(self):
        kwargs = dict(radius=.089, band=.005, density=998., dt_s=DT)
        fraction = np.array([1., 0., 0., .75])
        moisture = np.array([1., .6, 0., .2])
        both = BladeFilm(True, True, .0001, .15, .25, .107)
        effect = evaluate_film(both, moisture, fraction, np.zeros(4), np.full(4, .015),
                               np.zeros(4), np.ones(4)*.1, np.zeros(4), **kwargs)
        self.assertAlmostEqual(effect.mass_kg[1], 2*.107*np.pi*.089**2*998*.0001*.6)
        self.assertAlmostEqual(effect.inertia_kg_m2[1], effect.mass_kg[1]*(.7*.089)**2)
        self.assertAlmostEqual(effect.torque_Nm[1], .25*.6*.1)
        self.assertAlmostEqual(effect.next_wetness[1], .6*np.exp(-DT/.15))
        self.assertGreater(effect.next_wetness[3], moisture[3])
        self.assertEqual(effect.next_wetness[2], 0)

    def test_all_eight_blade_combinations_on_same_crossing(self):
        heights = np.r_[np.full(10, -.19), np.linspace(-.19, .035, 75), np.linspace(.035, -.09, 35)]
        options = list(product((False, True), repeat=3))
        traces = []
        for near, inertia, torque in options:
            traces.append(prescribe(build("coupled_exit", near_water_model="bai025" if near else "off",
                                           blade_film_inertia=inertia, blade_film_torque=torque), heights, 1900))
        baseline = prescribe(build("coupled_exit"), heights, 1900)
        np.testing.assert_array_equal([v.propeller.Q_Nm for v in baseline], [v.propeller.Q_Nm for v in traces[0]])
        def channel(trace, fn):
            return np.array([fn(v) for v in trace])
        q = [channel(trace, lambda v: v.propeller.Q_Nm) for trace in traces]
        thrust = [channel(trace, lambda v: v.propeller.T_N) for trace in traces]
        angular_acc = [channel(trace, lambda v: (v.electrical.shaft.omega_next_radps - v.current.shaft_speed_radps)/DT)
                       for trace in traces]
        mass = [channel(trace, lambda v: v.wet_diagnostics.water.film.mass_kg) for trace in traces]
        np.testing.assert_array_equal(q[2], q[0])
        np.testing.assert_array_equal(thrust[3], thrust[0])
        self.assertGreater(np.max(abs(thrust[4] - thrust[0])), 0)
        self.assertGreater(np.max(abs(angular_acc[2] - angular_acc[0])), 0)
        self.assertGreater(np.max(abs(angular_acc[1] - angular_acc[0])), 0)
        self.assertGreater(np.max(abs(q[5] - q[4] - q[1] + q[0])), 0)
        np.testing.assert_allclose(mass[1], mass[2], atol=1e-15)
        for trace in (traces[1], traces[-1]):
            for v in trace:
                shaft = v.electrical.shaft
                lhs = shaft.effective_inertia_kg_m2*(shaft.omega_next_radps - v.current.shaft_speed_radps)/DT
                np.testing.assert_allclose(lhs, v.electrical.bus.drive_Nm - shaft.Qstep_Nm, atol=1e-11)

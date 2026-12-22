from pathlib import Path
import json
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.backends.numpy_backend import solve
from amphisim.core.frames import rotation_WB
from amphisim.motor import advance
from amphisim.vehicle.assembly import assemble, rotor_terms
from amphisim.simulation.build import prepare, required_capabilities
from amphisim.simulation.initialize import TrimError, initialize

ROOT = Path(__file__).resolve().parents[1]


def prepare_hover(root=ROOT, overrides=None):
    config = ScenarioResolver(root).resolve("hover", overrides=overrides)
    later = {"reference_mode", "control_mode", "observation_mode", "allocation", "recording.level", "recording.plots"}
    stubs = {key: lambda: None for key in required_capabilities(config) if key[0] in later}
    return prepare(config, root, implementations=stubs)


class AirTrimTests(unittest.TestCase):
    def test_reference_hover_matches_independent_working_point(self):
        state, report = initialize(prepare_hover())
        np.testing.assert_allclose(report.thrust_N, 3.4323275, atol=1e-8, rtol=0)
        np.testing.assert_allclose(report.rpm, 9281.645905, atol=1e-6, rtol=0)
        np.testing.assert_allclose(report.propeller_torque_Nm, 0.051321966, atol=1e-9, rtol=0)
        np.testing.assert_allclose(report.electrical.I_A, 6.911866, atol=1e-6, rtol=0)
        self.assertAlmostEqual(report.electrical.bus_V, 16.569786, delta=1e-6)
        self.assertAlmostEqual(report.electrical.pack_A, 15.347569, delta=1e-6)
        np.testing.assert_allclose(state.duty, 0.5551167, atol=1e-8, rtol=0)
        self.assertLess(abs(report.electrical.residual_V), 1e-8)

    def test_fixed_duty_reproduces_body_and_shaft_balance(self):
        model = prepare_hover()
        state, report = initialize(model)
        result = advance(state.duty, state.shaft_speed_radps, report.propeller_torque_Nm,
                         model.clock.dt_s, model.powertrain, model.shaft_layout)
        np.testing.assert_allclose(result.shaft.omega_next_radps, state.shaft_speed_radps, atol=1e-8, rtol=0)
        np.testing.assert_allclose(result.bus.drive_Nm, report.propeller_torque_Nm, atol=1e-8, rtol=0)
        terms = rotor_terms(model.geometry.rotor_ids, rotation_WB(state.body.quaternion_wxyz),
                            model.geometry.hub_arm_B, model.shaft_layout.axis_B, report.thrust_N,
                            result.shaft.reaction_torque_B_Nm, version="trim_fixture")
        body = solve(model.dry_body, state.body, assemble(terms), model.clock.dt_s, advance=False)
        np.testing.assert_allclose(body.acceleration_W, 0, atol=1e-10, rtol=0)
        np.testing.assert_allclose(body.angular_acceleration_B, 0, atol=1e-10, rtol=0)

    def test_initializes_resolved_pose_and_independent_read_only_state(self):
        model = prepare_hover(overrides={"initial_position_xy_m": [1, 2], "initial_yaw_deg": 90})
        state, _ = initialize(model)
        another, _ = initialize(model)
        np.testing.assert_array_equal(state.body.position_W, [1, 2, 0.4])
        np.testing.assert_array_equal(state.body.velocity_W, [0] * 3)
        np.testing.assert_array_equal(state.body.angular_velocity_B, [0] * 3)
        np.testing.assert_allclose(rotation_WB(state.body.quaternion_wxyz) @ [1, 0, 0], [0, 1, 0], atol=1e-15)
        self.assertEqual(state.step, 0)
        self.assertFalse(state.wet_reference_valid.any())
        for field in ("shaft_speed_radps", "duty"):
            array = getattr(state, field)
            self.assertFalse(np.shares_memory(array, getattr(another, field)))
            with self.assertRaises(ValueError):
                array.setflags(write=True)

    def test_rejects_air_hover_outside_propeller_or_electrical_capacity(self):
        cases = (
            ("vehicles/quad_x_1400.json", ("mass_properties", "dry_mass_kg"), 100.0, "outside the static map"),
            ("propulsion/drive_7in.json", ("motor", "params", "current_limit_A"), 3.0, "above the current limit"),
            ("propulsion/drive_7in.json", ("battery", "params", "battery_resistance_ohm"), 1.0, "duty above 1"),
        )
        for relative, fields, value, error in cases:
            with self.subTest(fields=fields), TemporaryDirectory() as directory:
                root = Path(directory)
                copytree(ROOT / "configs", root / "configs")
                path = root / "configs" / relative
                data = json.loads(path.read_text(encoding="utf-8"))
                target = data
                for field in fields[:-1]:
                    target = target[field]
                target[fields[-1]] = value
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaisesRegex(TrimError, error):
                    initialize(prepare_hover(root))

    def test_rejects_unbalanced_tilt_and_distinguishes_wet_trim(self):
        with self.assertRaisesRegex(TrimError, "does not balance"):
            initialize(prepare_hover(overrides={"initial_roll_deg": 5}))
        for name in ("still_exit", "near_water_hover"):
            config = ScenarioResolver(ROOT).resolve(name)
            self.assertIn(("trim", "symmetric"), required_capabilities(config))
            self.assertNotIn(("trim", "air_symmetric"), required_capabilities(config))

    def test_feasible_mass_change_recomputes_the_working_point(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            copytree(ROOT / "configs", root / "configs")
            path = root / "configs/vehicles/quad_x_1400.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            data["mass_properties"]["dry_mass_kg"] = 0.7
            path.write_text(json.dumps(data), encoding="utf-8")
            state, report = initialize(prepare_hover(root))
        np.testing.assert_allclose(report.thrust_N, 1.71616375, atol=1e-9, rtol=0)
        np.testing.assert_allclose(report.force_residual_W_N, 0, atol=1e-9, rtol=0)
        self.assertTrue(np.all(report.rpm < 9281.645905))
        self.assertTrue(np.all(state.duty < 0.5551167))

    def test_loaded_bus_fallback_preserves_feasible_hover(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            copytree(ROOT / "configs", root / "configs")
            path = root / "configs/propulsion/drive_7in.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            data["battery"]["params"]["battery_resistance_ohm"] = 0.1
            path.write_text(json.dumps(data), encoding="utf-8")
            state, report = initialize(prepare_hover(root))
        self.assertAlmostEqual(report.electrical.bus_V, 15.117842326679, delta=1e-8)
        np.testing.assert_allclose(state.duty, 0.608431083400, atol=1e-8, rtol=0)
        np.testing.assert_allclose(report.shaft_torque_residual_Nm, 0, atol=1e-8, rtol=0)
        self.assertLessEqual(report.iterations, 20)

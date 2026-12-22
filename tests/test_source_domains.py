import unittest
from pathlib import Path

from amphisim.configuration import ScenarioResolver
from amphisim.simulation.build import prepare

ROOT = Path(__file__).resolve().parents[1]


class SourceDomainsTest(unittest.TestCase):
    def test_prepared_static_table_provenance(self):
        cfg = ScenarioResolver(ROOT).resolve("hover")
        table = prepare(cfg, ROOT).manifest()["static_table"]
        self.assertEqual(table["source_kind"], "bemt_theory")
        self.assertEqual(table["grid_rpm"], [0, 40000])
        self.assertEqual(table["measured_rpm"], {"air": None, "water": None})
        self.assertIsNone(table["residual_report"])

    def test_interval_union_loads_and_event_at_endpoint(self):
        import numpy as np

        from amphisim.results.crossing import Crossing
        from amphisim.results.domains import summarize_rule

        t = np.array([0., .001, .002, .003])
        outside = np.array([[1, 1], [0, 0], [0, 0], [1, 1]], dtype=bool)
        thrust = np.array([[2., 0.], [1., 0.], [1., 0.], [9., 0.]])
        torque = np.array([[1., 0.], [1., 0.], [2., 0.], [9., 0.]])
        events = (Crossing("M1", .0005, "entry"), Crossing("M2", .003, "exit"))
        result = summarize_rule(t, ("M1", "M2"), thrust, torque, events, outside=outside)
        self.assertEqual(result["all_rotors"]["outside_s"], .001)
        self.assertEqual(result["rotors"]["M2"]["outside_s"], .001)
        self.assertEqual(result["rotors"]["M1"]["outside_load_fraction"], {"T": .5, "Q": .25})
        self.assertEqual(result["rotors"]["M2"]["outside_load_fraction"], {"T": None, "Q": None})
        self.assertIs(result["rotors"]["M1"]["events"][0]["outside"], True)
        self.assertIs(result["rotors"]["M2"]["events"][0]["outside"], False)

        outside[:-1] = False
        last_only = summarize_rule(t, ("M1", "M2"), thrust, torque, events, outside=outside)
        self.assertEqual(last_only["all_rotors"]["outside_s"], 0.)
        enabled = np.ones_like(outside)
        enabled[0, 1] = False
        known = np.ones_like(outside)
        known[1:, 0] = False
        known[3, 1] = False
        outside[0, 0] = True
        partial = summarize_rule(t, ("M1", "M2"), thrust, torque, events,
                                 active=enabled, known=known, outside=outside)
        m1 = partial["rotors"]["M1"]
        self.assertEqual(m1["known_s"], .001)
        self.assertEqual(m1["unknown_s"], .002)
        self.assertEqual(m1["outside_load_fraction"], {"T": 1., "Q": 1.})
        unknown = summarize_rule(t, ("M1", "M2"), thrust, torque, events, reason="missing")
        self.assertEqual(unknown["rotors"]["M1"]["status"], "unknown")
        self.assertIsNone(unknown["rotors"]["M1"]["outside_s"])
        self.assertIsNone(unknown["rotors"]["M1"]["events"][0]["outside"])
        disabled = summarize_rule(t, ("M1", "M2"), thrust, torque, events, enabled=False)
        self.assertEqual(disabled["rotors"]["M1"]["status"], "not_applicable")

    def test_tampered_table_and_reserialized_identical_table(self):
        from hashlib import sha256
        import json
        from shutil import copytree
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temp:
            root = Path(temp)
            copytree(ROOT / "configs", root / "configs")
            table = root / "configs/calibrations/static_reference_v1.json"
            data = json.loads(table.read_text())
            rewritten = json.dumps(data, sort_keys=True).encode()
            table.write_bytes(rewritten)
            config = ScenarioResolver(root).resolve("hover")
            snapshot = prepare(config, root).manifest()
            self.assertEqual(snapshot["static_table"]["sha256"], sha256(rewritten).hexdigest())
            data["torque_water_Nm"][1] *= 1.01
            table.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "numerical digest"):
                prepare(config, root)

    def test_computable_fr_with_estimated_reference_and_missing_torque(self):
        import numpy as np

        from amphisim.results.domains import assess_domains
        from amphisim.results.schema import REGIME_CODE

        resolved = {
            "rotor_ids": ["M1", "M2"],
            "scenario": {"crossing": "exit", "transition": {"entry_model": "density_curve"}},
        }
        history = {
            "t": np.array([0., .001, .002]),
            "rpm": np.full((3, 2), 100.),
            "regime": np.full((3, 2), REGIME_CODE["exiting"]),
            "wet_reference_rpm": np.array([[120., 0.], [120., 120.], [120., 120.]]),
            "ref_valid": np.zeros((3, 2), dtype=bool),
            "exit_fr_outside": np.array([[True, True], [False, False], [False, False]]),
            "T": np.array([[2., 4.], [1., 1.], [0., 0.]]),
            "Q": np.array([[np.nan, 4.], [1., 1.], [0., 0.]]),
        }
        rule = assess_domains(history, resolved)["exit_fr"]
        self.assertEqual(rule["all_rotors"]["outside_s"], .001)
        self.assertEqual(rule["all_rotors"]["reason"], "partial_coverage")
        self.assertEqual(rule["rotors"]["M2"]["unknown_s"], .001)
        self.assertEqual(rule["rotors"]["M1"]["outside_load_fraction"], {"T": 2 / 3, "Q": 0.})
        history.pop("regime")
        self.assertEqual(assess_domains(history, resolved)["exit_fr"]["all_rotors"]["status"], "unknown")

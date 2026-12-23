import unittest
from pathlib import Path

from amphisim.validation.model_uncertainty import design, prepare_trial, select_wave
from amphisim.validation.model_freeze import rank_effects


class ModelUncertaintyTest(unittest.TestCase):
    def test_motor_mismatch_keeps_controller_and_other_rotors(self):
        root = Path(__file__).resolve().parents[1]
        plans = design()
        base = prepare_trial(root, "hover", plans["nominal"], .001)
        variant = prepare_trial(root, "hover", plans["m2_gain"], .001)
        self.assertEqual(base.manifest()["propulsion_sides"]["controller"],
                         variant.manifest()["propulsion_sides"]["controller"])
        self.assertEqual([motor.esc_gain for motor in variant.powertrain.motor_params], [1., .9, 1., 1.])

    def test_selection_includes_stability_flips_beyond_category_winner(self):
        def pair(value, flip):
            return {"valid": True, "flip": False, "run_pass_flip": False, "stability_flip": flip,
                    "signed_delta": {"final_height_error_m": value}}
        selected, _ = select_wave([("still_exit", "esc_gain-0.95", pair(.03, True)),
                                   ("still_exit", "esc_gain-0.9", pair(.2, False))], design())
        self.assertIn("esc_gain-0.95", selected)
        self.assertIn("esc_gain-0.9", selected)

    def test_effect_with_unmatched_events_remains_unresolved(self):
        key = "M2.local.final_exit_s"
        sides = {"propulsion_sides": {"controller": {}}, "controller": {}}
        crossing = {"rotor_id": "M2", "direction": "exit", "occurrence": 1}
        arms = [dict(status="complete", manifest=sides, metrics={key: time},
                     sampling={"local": {mode: [crossing] for mode in ("native", "even", "odd")}},
                     events={}, checks={}, passed=True, stability=None) for time in (1., 2., 1., 2.)]
        arms[1]["sampling"]["local"]["odd"] = []
        self.assertEqual(rank_effects(*arms)[key]["reason"], "critical or unmatched events")


if __name__ == "__main__":
    unittest.main()

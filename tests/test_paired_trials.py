import unittest
from amphisim.validation.paired_trials import ranking


class RankingTest(unittest.TestCase):
    def test_priority_ties_and_missing_factors(self):
        def observation(trim=False, flip=False, error=0., valid=True):
            return {"trim_failed":trim,"flip":flip,"signed_delta":{"final_height_error_m":error},
                    "interpretable":valid}
        cases = {"current_limit_A":[observation(trim=True,error=None)],
                 "esc_gain":[observation(flip=True)],"kv_rpm_per_V":[observation(error=.2)],
                 "no_load_current_A":[observation(error=.2)],"torque_air_Nm":[observation(valid=False)]}
        self.assertEqual([x[0] for x in ranking(cases)],
                         ["current_limit_A","esc_gain","kv_rpm_per_V","no_load_current_A"])

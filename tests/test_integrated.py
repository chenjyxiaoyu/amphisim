from copy import deepcopy
import unittest

from amphisim.validation.integrated_jobs import matching, check_samples
from amphisim.validation.integrated_report import four


class Integrated(unittest.TestCase):
    def setUp(self):
        self.base = dict(status='complete',clock=dict(dt_s=.001,intervals=1),job={},
            config=dict(scenario_id='exit',vehicle={},controller={},environment=dict(phase=[0.]),
                        effective_models=dict(water_rate='continuous'),scenario=dict(limited_sensor={})),
            initial=dict(body={},shaft_speed_radps=[0]*4,duty=[0]*4,previous_bus_V=16.8))

    def test_pair_contract(self):
        matching(self.base,deepcopy(self.base),True)
        for path in [('clock','dt_s'),('job','scale'),('config','environment','phase'),
                     ('config','scenario','limited_sensor'),('config','effective_models','water_rate'),
                     ('initial','duty')]:
            other = deepcopy(self.base)
            item = other
            for key in path[:-1]:
                item = item[key]
            item[path[-1]] = 2
            with self.assertRaises(ValueError):
                matching(self.base,other,True)

    def test_missing_or_corrupt_samples(self):
        for t in ([0],[0,.002],[0,.001]):
            with self.assertRaises(ValueError):
                check_samples(self.base,dict(t=t,T=[1.]))

    def test_mission_change_preserves_interaction(self):
        from amphisim.validation.integrated_report import METRICS
        rows = {k:dict.fromkeys(METRICS,v)|dict(mission=True) for k,v in zip('abcd',[1,3,2,1])}
        def effect():
            return next(four(rows,'common','abcd',[self.base]*4))
        self.assertEqual(effect()['interaction'],-3)
        self.assertTrue(effect()['sign_change'])
        rows['c']['mission'] = False
        self.assertTrue(effect()['mission_flip'])
        self.assertEqual(effect()['interaction'],-3)

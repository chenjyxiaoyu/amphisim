import unittest
from amphisim.validation.attribution import candidate
from amphisim.validation.system_scope import model


class Attribution(unittest.TestCase):
    def test_single_factor(self):
        base = model(dict(arm='VG'))
        for key in ('inverse', 'integral', 'delay'):
            m = candidate(base, key)
            self.assertIs(m.powertrain, base.powertrain)
            self.assertIs(m.load_estimator, base.load_estimator)
            self.assertEqual(m.priority_command.speed_feedback, .7)
            self.assertEqual(m.priority_command.loaded_feedforward, key == 'inverse')
            self.assertEqual(m.priority.args[0].integral_limit, 2 if key == 'integral' else 1)
            self.assertEqual(m.sensor.delay_s, .005 if key == 'delay' else 0)
        with self.assertRaises(ValueError):
            candidate(base, 'truth')

    def test_reject_leak_and_population_changes(self):
        from dataclasses import replace
        from amphisim.validation.attribution_report import guard, population
        base = model(dict(arm='VG'))
        arm = candidate(base,'inverse')
        guard(base,arm,'inverse')
        bad = replace(arm,priority_command=replace(arm.priority_command,
                      electrical=replace(arm.priority_command.electrical,open_circuit_V=9.)))
        for m in (bad,replace(arm,powertrain=model(dict(arm='')).powertrain),
                  replace(arm,sensor=None),candidate(base,'delay')):
            with self.assertRaises(ValueError):
                guard(base,m,'inverse')
        with self.assertRaises(ValueError):
            population({'one':False},{})

    def test_changed_acceptance_rejected(self):
        from amphisim.simulation.run import simulate
        from dataclasses import asdict
        from amphisim.validation.attribution_report import reassess
        from amphisim.simulation.build import prepare_scenario
        from pathlib import Path
        m = prepare_scenario(Path.cwd(),'hover',{'duration':.008},dict(recording=dict(level='full',plots=False)))
        run = simulate(m)
        a = run.report.acceptance
        reassess(m,run.history.arrays,a,asdict(run.trim))
        with self.assertRaises(ValueError):
            reassess(m,run.history.arrays,dict(a,passed=not a["passed"]),asdict(run.trim))

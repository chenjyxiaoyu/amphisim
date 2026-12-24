"""Recovery and configuration contract at public entry points."""
from pathlib import Path
import unittest

import numpy as np

from amphisim.configuration import ScenarioResolver
from amphisim.propeller.disk_shallow import advance_weights, targets


class ShallowRecoveryTest(unittest.TestCase):
    def test_closed_form_depths(self):
        clearances=np.array([.005,0,-.025,-.05,-.075,-.1])[:,None,None]
        quadrature=np.ones((1,1,2))
        linear,_,_=targets(clearances,quadrature,.005,.1)
        smooth,floor,cap=targets(clearances,quadrature,.005,.1,law="smoothstep")
        np.testing.assert_allclose(linear[:,0,0],[0,.005,.2575,.505,.7525,1.])
        np.testing.assert_allclose(smooth[:,0,0],[0,.005,.1646875,.505,.8453125,1.])
        self.assertTrue(np.all(np.diff(smooth,axis=0)>=0))
        self.assertTrue(np.all(floor<=smooth))
        self.assertTrue(np.all(smooth<=cap))
        used,next_weight=advance_weights(smooth[0],floor[0],cap[0],np.ones((1,2)),
                                         dt=.001,radius=.1,gravity=9.81,scale=1.)
        np.testing.assert_array_equal(used,0.)
        np.testing.assert_array_equal(next_weight,0.)

    def test_configuration_validation(self):
        resolver=ScenarioResolver(Path.cwd())
        params=dict(law="smoothstep",depth_ratio=1.,shallow_factor=.01)
        scene="attitude_priority_inclined_exit"
        def resolve(**patch):
            return resolver.resolve(scene,overrides=patch)
        resolve(contact_model="disk_shallow",shallow_recovery=params)
        for case in (dict(exponent=1.),dict(shallow_factor=True),dict(depth_ratio=float("inf")),
                     dict(shallow_factor=2.),dict(law="power"),dict(depth_ratio=0.),dict(other=0.)):
            with self.subTest(case=case), self.assertRaises(ValueError):
                resolve(contact_model="disk_shallow",shallow_recovery=params|case)
        with self.assertRaises(ValueError):
            resolve(contact_model="hub_curve",shallow_recovery=params)

    def test_prepare_and_resume_with_recovery_identity(self):
        from amphisim.simulation.build import prepare
        from amphisim.simulation.checkpoint import Checkpoint, restore
        from amphisim.simulation.initialize import initialize
        from amphisim.simulation.step import Workspace, step

        root=Path.cwd()
        resolver=ScenarioResolver(root)
        default=dict(contact_model="disk_shallow")
        nominal=dict(law="power",depth_ratio=1.,shallow_factor=.01,exponent=1.)
        smooth=dict(law="smoothstep",depth_ratio=1.,shallow_factor=.01)
        def model(patch,**kwargs):
            return prepare(resolver.resolve("spectrum_coupled_exit",overrides=default|patch),root,**kwargs)
        base=model({})
        explicit=model(dict(shallow_recovery=nominal))
        different=model(dict(shallow_recovery=smooth))
        with self.assertRaises(ValueError):
            model(dict(shallow_recovery=nominal|dict(depth_ratio=.001)))
        state,_=initialize(base)
        first,following=step(base,state,None,Workspace(),advance=True)
        explicit_view,_=step(explicit,state,None,Workspace(),advance=True)
        np.testing.assert_array_equal(first.propeller.used,explicit_view.propeller.used)
        np.testing.assert_array_equal(first.duty,explicit_view.duty)
        checkpoint=Checkpoint(base.model_digest,following)
        with self.assertRaisesRegex(ValueError,"digest"):
            restore(different,checkpoint)
        direct,_=step(base,following,None,Workspace(),advance=True)
        resumed,_=step(base,restore(base,checkpoint),None,Workspace(),advance=True)
        np.testing.assert_array_equal(direct.propeller.used,resumed.propeller.used)
        cross=model({},shallow_channels=(nominal,smooth))
        state,trim=initialize(cross)
        view,_=step(cross,state,None,Workspace(),advance=True)
        self.assertEqual(view.propeller.used.shape,(4,2))
        self.assertEqual(cross.manifest()["shallow_recovery"]["channels"][1]["law"],"smoothstep")

    def test_pressure_reference_is_excluded_from_selection(self):
        from amphisim.validation.shallow_feedback import select

        key=dict(history="inclined",kind="direct",memory=1,rotor="M1",channel="T",window="common",
                 law="power-1",depth=1.,peak=10.,impulse=5.)
        fixed=[dict(key,shallow=.01),dict(key,shallow=1.,peak=200.)]
        chosen=select(fixed,[dict(key,shallow=.01)])
        self.assertEqual({tuple(arm["parameters"]) for arm in chosen},
                         {("power-1",1.,.01),("power-2",1.,.01),("smoothstep",1.,.01)})

    def test_equal_task_outcomes_can_still_trigger_a_ranking_refinement(self):
        from amphisim.validation.shallow_closed import ranking_reversed
        from amphisim.validation.joint import INCLINED

        closed=[dict(law="power-1",depth=1.,shallow=.01,M1_T_peak=3.,passed=True),
                dict(law="power-2",depth=1.,shallow=.01,M1_T_peak=2.,passed=True)]
        base=dict(history=f"{INCLINED}-15-disk_shallow-load_aware-nominal-0-1000-1",
                  window="common",rotor="M1",channel="T",depth=1.,shallow=.01,impulse="")
        shaft=[dict(base,law="power-1",peak=1.),dict(base,law="power-2",peak=2.)]
        self.assertTrue(ranking_reversed(closed,[0,1],INCLINED,15,"nominal",shaft))
        closed[0]["M1_T_peak"]=1.
        self.assertFalse(ranking_reversed(closed,[0,1],INCLINED,15,"nominal",shaft))


if __name__=="__main__":
    unittest.main()

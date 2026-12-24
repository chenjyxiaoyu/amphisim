import unittest
from dataclasses import asdict

import numpy as np

from amphisim.control.load_estimate import EstimateState, LoadEstimator
from amphisim.control.observations import Observation, ObservationTimeout
from amphisim.core.types import BodyState


class LoadEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.obs=Observation.from_measurement(BodyState(
            [0,0,0],[0,0,0],[1,0,0,0],[0,0,0]),np.full(4,40.))
        self.system=LoadEstimator("C3","edge",np.zeros((4,3)),np.zeros((4,1,3)),.08,.005,
            np.full(4,2e-5),lambda speed:(np.zeros(4),np.ones(4)),
            (lambda duty,speed:(np.asarray(duty),np.zeros(4,dtype=bool)),),
            lambda h:np.full((4,2),.5))

    def test_integrates_commands_by_effective_duration(self):
        state=EstimateState().issue(0.,[.2]*4)
        _,state,_=self.system.update(state,0.,0.,self.obs,[True]*4,.001)
        state=state.issue(.00025,[.6]*4).issue(.001,[1.]*4)
        _,next_state,diagnostics=self.system.update(state,.002,.001,self.obs,[True]*4,.001)
        np.testing.assert_allclose(diagnostics[1],.5)
        reloaded=EstimateState.from_snapshot(asdict(state))
        self.assertEqual(next_state,self.system.update(reloaded,.002,.001,self.obs,[True]*4,.001)[1])

    def test_holds_duplicates_and_rejects_unavailable_timestamps(self):
        state=EstimateState().issue(0.,[.5]*4)
        w,state,_=self.system.update(state,.001,.001,self.obs,[True]*4,.001)
        for stamp,reason in ((.001,"duplicate"),(.0005,"out_of_order")):
            repeated,candidate,diagnostics=self.system.update(state,.002,stamp,self.obs,[False]*4,.001)
            np.testing.assert_array_equal(repeated,w)
            self.assertIs(candidate,state)
            self.assertTrue(np.all(diagnostics[-1]==reason))
        with self.assertRaises(ObservationTimeout):
            self.system.update(state,.01,.001,self.obs,[True]*4,.001)
        with self.assertRaises(ValueError):
            self.system.update(state,0.,.001,self.obs,[True]*4,.001)

    def test_low_speed_freezes_shaft_evidence(self):
        state=EstimateState(stamp=0.,speed=(0.,)*4).issue(0.,[.5]*4)
        stopped=Observation.from_measurement(self.obs.body,np.zeros(4))
        _,_,debug=self.system.update(state,.001,.001,stopped,[True]*4,.001)
        self.assertTrue(np.all(debug[-1]=="low_speed_or_stop"))
        np.testing.assert_array_equal(debug[-2],0.)

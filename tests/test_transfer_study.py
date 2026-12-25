import unittest
import numpy as np
from amphisim.validation.rotor_transfer import normalize


class Transfer(unittest.TestCase):
    def test_normalize(self):
        np.testing.assert_allclose(normalize(np.array([1, 3, 5]), 5, 1), [0, .5, 1])
        with self.assertRaises(ValueError):
            normalize(np.ones(2), 1, 1)

    def test_release(self):
        from amphisim.propeller.release_study import bounded
        t = np.ones((3,2))
        target,used,future = bounded(t,t,np.array([0,.0025,.005]),np.zeros(3),.09,9.81,.001,1.)
        for result in (target,used,future):
            np.testing.assert_allclose(result,[[1,1],[.5,.5],[0,0]])

    def test_transport(self):
        from amphisim.validation.transport import balance
        for u in (0,2):
            row = balance(1.,0.,1.,0.,2.,2.,u)
            self.assertEqual(row['out_momentum'],u)
            self.assertEqual(row['delta_energy'],-2)
        with self.assertRaisesRegex(ValueError,'mass'):
            balance(1.,0.,0.,0.,2.,2.,2.)

    def test_duplicate(self):
        from amphisim.validation.surface_transfer import check_signal
        with self.assertRaisesRegex(ValueError,'near.*2'):
            check_signal('near',np.array([0.,0.,2.]),np.array([0.,0.,1.]))

    def test_rewet_and_no_memory(self):
        from amphisim.propeller.release_study import bounded
        t = np.ones((2,2))
        args = np.array([-.01,.005]),np.zeros(2),.09,9.81,.001
        _,used,future = bounded(t,t,*args,1.)
        np.testing.assert_array_equal(future,[[1,1],[0,0]])
        wet = (np.full(2,-.02),*args[1:])
        _,used,next_step = bounded(t,future,*wet,1.)
        np.testing.assert_array_equal(used,[[1,1],[0,0]])
        self.assertTrue(np.all(next_step[1]>0))
        _,used,_ = bounded(t,future,*wet,0.)
        np.testing.assert_array_equal(used,t)

    def test_fixed_mass(self):
        from amphisim.validation.transport import balance
        row = balance(.2,0,0,.2,3,3,0)
        self.assertEqual(row['required_impulse'],0)
        self.assertEqual(row['loss_or_external'],0)

    def test_impact_exclusion(self):
        from amphisim.validation.film_platform import impact
        from amphisim.validation.system_scope import model
        traces = []
        result = list(impact(model(dict(arm='')),1.,.25,.001,transport_trace=traces))
        self.assertEqual(len(traces),240)
        self.assertAlmostEqual(sum(v[False,True][0]-v[False,False][0] for v in traces)*.001,
                               result[1]['transport_Ns'])
        self.assertGreater(result[1]['transport_Ns'],0)

    def test_diagnostic_isolation(self):
        from amphisim.validation.transfer_jobs import setup
        m = setup(17,'no_vortex')
        self.assertFalse(m.wet_step.water.vortex)
        self.assertIsNotNone(m.wet_step.water.grid)
        self.assertIsNone(setup(17,'no_wake').wet_step.water.grid)

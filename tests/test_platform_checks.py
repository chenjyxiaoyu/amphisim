import unittest

import numpy as np

from amphisim.validation.platform_checks import windows, inflow, passages


class PlatformChecks(unittest.TestCase):
    def test_half_open_windows(self):
        self.assertEqual(windows([True, False, True, True]), [(0, 1), (2, 4)])

    def test_static_and_reverse(self):
        j, transverse = inflow(np.array([[0,0,1],[0,0,-1],[0,0,1]]), [0,0,1], np.array([60,60,0]), .2)
        np.testing.assert_allclose(j, [5,-5,np.nan])
        np.testing.assert_array_equal(transverse, 0)

    def test_passages(self):
        self.assertAlmostEqual(passages([0,.25,.5], [120,0,120], 2), 1.)

    def test_geometry_release_and_ratio(self):
        from amphisim.validation.contact_platform import check_release
        from amphisim.validation.hull_platform import check_ratio
        with self.assertRaisesRegex(ValueError,"sample 1"):
            check_release(np.array([False,True]),np.array([2.,1.]))
        with self.assertRaises(AssertionError):
            check_ratio(1.,1000.,np.array([.00085]),.95)

    def test_film_reaction_and_missing_input(self):
        from amphisim.validation.film_platform import check_budget
        a = np.array([.1])
        check_budget(a,a,2*a,-22*a,10.,2.,1.)
        for force,pickup in ((-24*a,a),(-22*a,0*a)):
            with self.assertRaises((ValueError,AssertionError)):
                check_budget(a,pickup,2*a,force,10.,2.,1.)

    def test_wave_and_phase(self):
        from amphisim.validation.wave_platform import controlled, derivatives
        from amphisim.validation.inflow_platform import phase
        model = controlled(17)
        result = derivatives(model.wet_step.water.surface)
        for key in ("moving_error","fixed_error","slope_error","acceleration_error"):
            self.assertLess(result[key],1e-7)
        for case in ("dry","deep","symmetric"):
            rows = list(phase(model,300,8,case))
            self.assertEqual(len(rows),64)
            np.testing.assert_allclose([r["mean"] for r in rows[::8]],rows[0]["mean"],atol=1e-12)

    def test_unknown_permissions_and_causal_clock(self):
        from amphisim.control.observations import ObservationTimeout
        from amphisim.simulation.sensors import Measurement
        from amphisim.control.load_aware import EstimateState
        from amphisim.validation.wave_platform import controlled
        model = controlled(15)
        for key in ("bus","current","weight_used"):
            with self.assertRaises(TypeError):
                Measurement(0,None,(),**{key:0})
        state = EstimateState(stamp=.001)
        estimator = model.load_estimator
        for stamp,label in ((0.,"out_of_order"),(.001,"duplicate")):
            result = estimator.evidence(state,.001,stamp,np.ones(4))
            self.assertTrue((result[-1]==label).all())
        with self.assertRaises(ValueError):
            estimator.evidence(state,.001,.002,np.ones(4))
        with self.assertRaises(ObservationTimeout):
            estimator.evidence(state,.02,.001,np.ones(4))

    def test_fixed_observations_ignore_plant_and_drive(self):
        from pathlib import Path
        from amphisim.validation.contact_closed import make_model,WAVE
        from amphisim.simulation.initialize import initialize
        from amphisim.simulation.step import step,Workspace
        models = [make_model(Path.cwd(),WAVE,arm,.001,1.,15,contact_model=policy)
                  for arm,policy in (("W","hub_curve"),("joint","disk_shallow"))]
        state,_ = initialize(models[0])
        for _ in range(4):
            a,next_state = step(models[0],state,None,Workspace(),advance=True)
            b,_ = step(models[1],state,None,Workspace(),advance=True)
            np.testing.assert_array_equal(a.duty,b.duty)
            state = next_state

    def test_hull_negative_controls(self):
        from types import SimpleNamespace
        from amphisim.validation.hull_platform import check_assembly
        dry = SimpleNamespace(mass_kg=1.,inertia_B=np.eye(3))
        terms = SimpleNamespace(force_W=np.array([[0.,0.,2.]]),moment_B=np.array([[1.,0.,0.]]))
        force,moment = terms.force_W[0],terms.moment_B[0]
        for f,m,n in ((0*force,moment,2),(force,-moment,2),(force,moment,3)):
            with self.assertRaises(AssertionError):
                check_assembly(f,m,n*np.eye(6),dry,np.eye(6),terms)

    def test_wake_clock_and_boundary(self):
        from amphisim.environment.wake_grid import WakeGrid
        from amphisim.validation.wave_platform import impulse
        grid = WakeGrid.build(.0889,.2,9.80665)
        hubs = np.array([[.14,.14],[-.14,.14],[-.14,-.14],[.14,-.14]])
        history,frame = impulse(grid,hubs,1,2,"grid")
        np.testing.assert_array_equal(history[:2],0.)
        self.assertLess(history[2,0],0.)
        self.assertGreater(frame.center_m[0],0.)
        self.assertEqual(grid.sample(frame,np.array([[3.,0.]]))[0][0],0.)

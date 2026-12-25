import unittest
import numpy as np
from amphisim.validation.external_audit import validate, longest_clock_segment
from amphisim.validation.external_report import check_partition, check_figures
from amphisim.validation.resolution_audit import check_clock, sequences
from amphisim.validation.joint_analysis import align, direction
from amphisim.validation.divergence import investigate
from amphisim.propeller.disk import DiskGrid


class ExternalAudit(unittest.TestCase):
    def test_bad_samples(self):
        validate(-.1,-.2,-1,2)
        for values in [(0.1,0.1,1,5),(.1,.2,-1,5),(.1,.2,1,2),(.1,.2,np.nan,2)]:
            with self.assertRaises(ValueError):
                validate(*values)

    def test_clock_break(self):
        self.assertEqual(longest_clock_segment([0,.0025,.005,.001,.0035]),((0,2),1))

    def test_figure_leak(self):
        assignment = dict.fromkeys(('fig2_train','fig3_fast','fig3_slow','fig3_low','fig3_high'),'source_check')
        check_figures(assignment)
        assignment['fig3_fast'] = 'development'
        with self.assertRaises(ValueError):
            check_figures(assignment)

    def test_partition(self):
        trials = [dict(rotor=r,trial=i,speed=v,level=k,direction=d,
                       sha256=str((r,i,v,k,d)),split='source_check' if r=='2' else
                       'reserve_speed' if v in (60,140) else 'development')
                  for r in '25' for i in range(1,6) for v in (20,60,100,140,180)
                  for k in (50,52,53,54,55) for d in ('AW','WA')]
        check_partition(trials)
        for bad in [trials[:-1],trials[:-1]+[trials[0]],
                    trials[:-1]+[dict(trials[-1],sha256=trials[0]['sha256'])],
                    trials[:-1]+[dict(trials[-1],split='reserve_speed')]]:
            with self.assertRaises(ValueError):
                check_partition(bad)


class ResolutionAudit(unittest.TestCase):
    def test_clock(self):
        check_clock([0,.001],.001)
        for t in [[0,.001,0],[0,.002]]:
            with self.assertRaises(ValueError):
                check_clock(t,.001)

    def test_missing(self):
        a = dict(crossings={k:dict(M1=[]) for k in ('local','background')})
        h = dict(t=np.arange(4)*.001,disk_min_clearance_m=np.array([[-.01],[0],[.003],[.006]]))
        seq = dict(sequences(a,h,0))
        self.assertFalse(align(seq['wet'],[])['resolved'])
        self.assertEqual(seq['band'][0]['time_s'],.003)
        self.assertEqual(seq['wet'][0]['time_s'],.001)

    def test_peak_and_impulse_independent(self):
        self.assertFalse(investigate(1.,1.1,'T',.05)['stable'])
        self.assertTrue(investigate(.1,.101,'T',.02)['stable'])
        self.assertIsNone(direction(1.,2.,2.,1.,True))

    def test_quadrature(self):
        grid = DiskGrid.build([[0,0,1]],.1)
        shifted = DiskGrid.build([[0,0,1]],.1,phase_cells=.25)
        np.testing.assert_allclose(grid.load_weights,shifted.load_weights)
        self.assertFalse(np.array_equal(grid.offset_B,shifted.offset_B))

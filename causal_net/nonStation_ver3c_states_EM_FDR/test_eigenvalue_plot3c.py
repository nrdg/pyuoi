"""Spectrum QA keeps self-history, all source columns, and data-driven zoom."""
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
from PlotterPrismEM3c import Plotter
from prism_EM_eval3c import normalize_plot_letters


class EigenvaluePlotTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.plot = Plotter(SimpleNamespace(prjName='test', outPath=self.temp.name,
                                           noXterm=True, plotFormat='png'))
        self.addCleanup(lambda: self.plot.plt.close('all'))

    def test_debias_full_matrix_not_stage_b_or_zero_diagonal(self):
        A = np.array([[0.7, -0.1, 0.0], [0.1, 0.7, 0.0], [0.0, 0.0, 0.8]])
        fit = {'A_hat': np.zeros((3, 3)), 'A_debias': A,
               'neuron_type': np.array([1, -1, 0])}
        metadata = {'fit_type': 'prismEM_deBias_stageC', 'short_name': 'fixture'}
        values = self.plot.A_eigenvalues(fit, metadata)
        np.testing.assert_allclose(np.sort_complex(values), np.array([0.7-0.1j, 0.7+0.1j, 0.8]))
        np.testing.assert_array_equal(fit['A_debias'], A)
        ax = self.plot.plt.figure('l').axes[0]
        self.assertGreater(ax.get_xlim()[0], 0.6)
        self.assertLess(ax.get_xlim()[1], 0.9)
        self.assertLess(max(abs(v) for v in ax.get_ylim()), 0.2)
        self.assertEqual(ax.get_aspect(), 1.0)
        self.assertEqual(ax.patches[0].radius, 1)
        self.assertTrue(ax.patches[0].get_clip_on())
        self.plot.display_all()
        self.assertEqual(normalize_plot_letters(['l']), 'l')

    def test_real_and_zero_spectra_have_finite_nonzero_limits(self):
        for i, A in enumerate((np.zeros((2, 2)), np.diag([0.6, 0.8]))):
            self.plot.A_eigenvalues({'A_hat': A}, {}, figId=str(i))
            ax = self.plot.plt.figure(str(i)).axes[0]
            for limits in (ax.get_xlim(), ax.get_ylim()):
                self.assertTrue(np.all(np.isfinite(limits)))
                self.assertGreater(limits[1], limits[0])
        self.plot.display_all()


if __name__ == '__main__':
    unittest.main()

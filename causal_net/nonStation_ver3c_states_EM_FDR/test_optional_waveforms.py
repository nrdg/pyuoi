"""Regression checks for biological recordings with optional raw waveforms."""
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from toolbox.Util_NumpyIOv2 import read_data_npz
from view_bioexp import _require_bioexp
import prism_EM_eval3c as evaluation


class OptionalWaveformsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.source = self.base / 'well000'
        self.source.mkdir()
        self.output = self.base / 'spikesData'
        self.output.mkdir()
        np.save(self.source / 'spike_times.npy', {
            3: np.array([0.1, 0.5, 1.0]),
            4: np.array([0.2, 0.4, 0.6, 1.0]),
        })
        pd.DataFrame({'unit_id': [3, 4], 'loc_x': [0., 17.5],
                      'loc_y': [0., 0.]}).to_excel(
            self.source / 'metrics_curated.xlsx', index=False)

    def preprocess(self):
        return subprocess.run([
            sys.executable, str(Path(__file__).with_name('prep_bioexp3c.py')),
            '--expPath', str(self.base), '--sessionName', 'well000',
            '--dataPath', str(self.output), '--shortName', 'fixture',
        ], capture_output=True, text=True)

    def read_bio(self):
        return read_data_npz(self.output / 'fixture.bioExp.npz', verb=0)

    def test_missing_waveforms_produce_both_archives(self):
        result = self.preprocess()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        bio, md = self.read_bio()
        spikes, spike_md = read_data_npz(self.output / 'fixture.spikes.npz', verb=0)
        self.assertFalse(_require_bioexp(bio, md))
        self.assertNotIn('raw_mean_templates', bio)
        self.assertEqual(spikes['spikes'].shape, (101, 2))
        self.assertEqual(md['bioexp']['well_num'], 'well000')
        self.assertIsNone(md['bioexp']['chip_ID'])
        for metadata in (md, spike_md):
            self.assertIs(metadata['waveforms_available'], False)
            self.assertIn('missing', metadata['waveforms_unavailable_reason'])
            self.assertTrue(metadata['waveform_source_file'].endswith('raw_mean_templates.npy'))

    def test_present_waveforms_remain_valid(self):
        np.save(self.source / 'raw_mean_templates.npy', {
            unit: {'raw_mean_template': np.array([0., -float(unit), 1.]),
                   'primary_channel': unit, 'unit_id': unit,
                   'ms_before': 1., 'ms_after': 2., 'n_spikes_used': 3}
            for unit in (3, 4)
        })
        result = self.preprocess()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        bio, md = self.read_bio()
        self.assertTrue(_require_bioexp(bio, md))
        self.assertIsNone(md['waveforms_unavailable_reason'])
        np.testing.assert_array_equal(bio['waveform_unit_ids'], bio['MEA_idx'])
        _, spike_md = read_data_npz(self.output / 'fixture.spikes.npz', verb=0)
        self.assertIs(spike_md['waveforms_available'], True)
        # Valid waveforms with too few classified nodes must not abort QA.
        from PlotterPrismEM3c import Plotter
        plotter = Plotter.__new__(Plotter)
        for node_types in (np.zeros(2), np.array([1, -1])):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                for kind in (1, -1):
                    plotter.neuron_waveforms_by_nedge(
                        {'A_hat': np.zeros((2, 2))}, bio, md, node_types, kind)
            self.assertIn('skipping excitatory waveform QA', output.getvalue())
            self.assertIn('skipping inhibitory waveform QA', output.getvalue())
        # A true flag must still enforce the required waveform records.
        del bio['raw_mean_templates']
        with self.assertRaises(AssertionError):
            _require_bioexp(bio, md)

    def test_malformed_present_file_is_not_treated_as_missing(self):
        np.save(self.source / 'raw_mean_templates.npy', np.ones((2, 3)))
        result = self.preprocess()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('must contain a scalar NumPy object', result.stderr)
        self.assertFalse((self.output / 'fixture.spikes.npz').exists())

    def test_evaluation_skips_only_waveform_plots(self):
        result = self.preprocess()
        self.assertEqual(result.returncode, 0, result.stderr)
        args = SimpleNamespace(basePath=str(self.base), dataName='fit',
                               showPlots=['f', 'j', 'k'], verb=0,
                               maxNeurons=100, edgeStubLength=10.)
        fit = {'A_hat': np.zeros((2, 2)), 'neuron_type': np.array([1, -1]),
               'single_rates': np.array([3., 4.]), 'neuron_Sedge': np.zeros(2)}
        md = {'data_type': 'bioExp', 'provenance': {'experiment_name': 'fixture'}}
        plot = Mock()
        output = io.StringIO()
        with patch.object(evaluation, 'parse_args', return_value=args), \
             patch.object(evaluation, 'load_fit', return_value=(fit, md, 'fit.npz', 'fit')), \
             patch.object(evaluation, 'display_fit_data', return_value=fit), \
             patch.object(evaluation, 'Plotter', return_value=plot), \
             contextlib.redirect_stdout(output):
            evaluation.main()
        plot.neuron_spatial_edges_split.assert_called_once()
        plot.neuron_waveforms_by_nedge.assert_not_called()
        self.assertIn('skipping waveform QA plots jk', output.getvalue())


if __name__ == '__main__':
    unittest.main()

"""Experimental viewing needs no truth; simulation viewing retains its checks."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from toolbox.Util_NumpyIOv2 import write_data_npz


class SpikeViewerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.folder = self.base / 'spikesData'
        self.folder.mkdir()
        self.spikes = np.tile(np.array([[0, 1, 0], [1, 0, 1]], dtype=np.uint8), (50, 1))
        self.rates = self.spikes.mean(axis=0) / 0.01

    def write(self, suffix, data, metadata):
        write_data_npz(data, self.folder / ('fixture.' + suffix + '.npz'), metaD=metadata, verb=0)

    def spikes_file(self, data_type):
        self.write('spikes', {'spikes': self.spikes, 'single_rates': self.rates},
                   {'data_type': data_type, 'time_step_sec': 0.01, 'num_neurons': 3})

    def run_viewer(self, extra=()):
        return subprocess.run([
            sys.executable, str(Path(__file__).with_name('view_spikesTrain3.py')),
            '--basePath', str(self.base), '--dataName', 'fixture',
            '-T', '0', '1', '-p', 'a', 'b', '-X'] + list(extra),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)

    def assert_success(self, result, stem):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for letter in ('1', '2'):
            path = self.base / 'plots' / (stem + '_' + letter + '.png')
            self.assertTrue(path.is_file(), str(path))
            self.assertGreater(path.stat().st_size, 0)

    def test_experimental_default_and_explicit_input_without_truth(self):
        self.spikes_file('bioExp')
        for extra in ((), ('-m', '-1')):
            result = self.run_viewer(extra)
            self.assert_success(result, 'fixture')
            self.assertIn('ground truth unavailable', result.stdout)
        self.assertFalse(list(self.folder.glob('*Truth*')))

    def test_simulation_missing_truth_is_still_an_error(self):
        self.spikes_file('simPrism')
        result = self.run_viewer()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('missing prismTruth', result.stderr)

    def test_simulation_with_truth_keeps_overlays(self):
        self.spikes_file('simPrism')
        self.write('prismTruth', {'S_true': np.zeros(100, dtype=int),
                                 'S_oracle': np.zeros(100, dtype=int)},
                   {'oracle_eval': {'avr_score': 1.0, 'score_per_state': [1.0]}})
        result = self.run_viewer()
        self.assert_success(result, 'fixture_state-1')
        self.assertIn('loaded prismTruth', result.stdout)

    def test_forward_simulation_keeps_truth_diagnostics(self):
        self.spikes_file('forwardPrism')
        self.write('forwardTruth', {'S_forward': np.zeros(100, dtype=int),
                                   'num_clipped_neurons_time': np.zeros(100, dtype=int),
                                   'clipped_neuron_quartiles': np.zeros(4)},
                   {'data_type': 'forwardPrismTruth'})
        result = self.run_viewer()
        self.assert_success(result, 'fixture_forward')
        self.assertIn('loaded forwardTruth', result.stdout)

    def test_static_simulation_default_falls_back_to_truth_directory(self):
        self.folder = self.base / 'truthDale'
        self.folder.mkdir()
        self.write('spikes', {'spikes': self.spikes[None, :, :],
                             'single_rates': self.rates[None, :]},
                   {'data_type': 'simDale', 'time_step_sec': 0.01})
        self.write('simTruth', {}, {'dale_conf': {'spectral_radius': 0.8}})
        self.assert_success(self.run_viewer(), 'fixture_state0')


if __name__ == '__main__':
    unittest.main()

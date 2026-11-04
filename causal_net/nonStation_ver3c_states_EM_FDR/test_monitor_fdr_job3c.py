"""Monitor uses existing allocations and stops after terminal scheduler state."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from monitor_fdr_job3c import sample_job


class MonitorTest(unittest.TestCase):
    def test_queue_states_and_existing_allocation_probe(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / 'logs').mkdir()
            (run / 'logs/pipeline_123_0.out').write_text('STAGE bags start elapsed=600\n')
            for state in ('PENDING', 'RUNNING', ''):
                calls = []
                def runner(command, **kwargs):
                    calls.append(command)
                    output = state if command[0] == 'squeue' else 'sample'
                    return subprocess.CompletedProcess(command, 0, output, '')
                result, finished = sample_job(123, run, 3, runner)
                self.assertEqual(finished, not state)
                if state == 'RUNNING':
                    self.assertIn('STAGE bags', result['stage'])
                    self.assertIn('--jobid=123', calls[1])
                    self.assertIn('--overlap', calls[1])
                    self.assertIn('--nodes=3', calls[1])
                elif state:
                    self.assertEqual(len(calls), 1)
                else:
                    self.assertEqual(calls[1][0], 'sacct')
                self.assertNotIn('sbatch', [c[0] for c in calls])


if __name__ == '__main__':
    unittest.main()

"""Check dependency ordering, GPU packing and failures without contacting SLURM."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from submit_fdr_pipeline3c import create_workflow, parse_args, submit_workflow
from prepare_run_directory3c import prepare_run_directory


class FDRWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        (self.base / 'spikesData').mkdir()
        # The launcher checks existence; the trainers validate NPZ schemas.
        (self.base / 'spikesData' / 'recording.spikes.npz').touch()
        self.cli = ['--basePath', str(self.base), '--dataName', 'recording',
                    '--num_states', '2', '--time_range_sec', '0', '1799.01']

    def workflow(self, extra=()):
        return create_workflow(parse_args(self.cli + list(extra)))

    def test_prepare_scripts_request_whole_nodes_and_bind_one_gpu_per_bag(self):
        plan = self.workflow()
        self.assertEqual(plan['job_ids'], {})
        self.assertEqual(plan['array'], '0-2%3')
        self.assertEqual(plan['max_parallel_gpus'], 12)
        self.assertEqual(plan['gpus_per_bag'], 1)
        scripts = {stage: Path(path).read_text() for stage, path in plan['scripts'].items()}
        for path in list(plan['scripts'].values()) + [plan['bag_worker'], plan['reference_worker']]:
            subprocess.run(['bash', '-n', path], check=True)
        for stage, script in scripts.items():
            nodes = plan['reference_nodes'] if stage == 'reference' else 1
            self.assertIn('#SBATCH --nodes={}\n#SBATCH --exclusive\n'.format(nodes), script)
            self.assertIn('#SBATCH --gpus-per-node=4\n', script)
        self.assertEqual(plan['reference_nodes'], 3)
        self.assertEqual(plan['reference_gpus'], 12)
        self.assertEqual(plan['reference_batch_size'], 1365)
        self.assertIn('--nodes=3 --ntasks=3 --ntasks-per-node=1', scripts['reference'])
        self.assertIn('--gpus-per-node=4', scripts['reference'])
        reference_worker = Path(plan['reference_worker']).read_text()
        self.assertIn('--nnodes=3', reference_worker)
        self.assertIn('--nproc_per_node=4', reference_worker)
        self.assertIn('--node_rank="${SLURM_PROCID:?}"', reference_worker)
        self.assertEqual(reference_worker[reference_worker.index('--batch_size'):].split()[1], '1365')
        self.assertIn('--ntasks=4', scripts['bags'])
        self.assertIn('--gpus-per-task=1', scripts['bags'])
        self.assertIn('--gpu-bind=single:1', scripts['bags'])
        self.assertIn(plan['fit_names']['reference'], Path(plan['bag_worker']).read_text())
        self.assertIn(plan['fit_names']['bags'], scripts['finish'])
        self.assertLess(scripts['finish'].index('prism_EM_FDR_Bags_aggregate3c.py'),
                        scripts['finish'].index('prism_deBiasFit3c.py'))
        self.assertLess(scripts['finish'].index('prism_deBiasFit3c.py'),
                        scripts['finish'].index('prism_EM_eval3c.py'))

    def test_submissions_wait_for_reference_then_entire_array(self):
        plan = self.workflow()
        commands = []

        def scheduler(command, **kwargs):
            commands.append(command)
            return subprocess.CompletedProcess(command, 0, '{};perlmutter\n'.format(100 + len(commands)), '')

        submit_workflow(plan, scheduler)
        self.assertEqual(len(commands), 3)
        self.assertIn('--dependency=afterok:101', commands[1])
        self.assertIn('--array=0-2%3', commands[1])
        self.assertIn('--dependency=afterok:102', commands[2])
        for command in commands[1:]:
            self.assertIn('--kill-on-invalid-dep=yes', command)
            self.assertIn('--export=ALL,PRISM_RUN_JOB_ID=101', command)
        self.assertEqual(plan['status'], 'submitted')
        self.assertEqual(plan['results_directory'], str(self.base / '101'))

    def test_partial_submission_failure_cancels_existing_jobs(self):
        for fail_at in (2, 3):
            plan = self.workflow()
            commands = []

            def scheduler(command, **kwargs):
                commands.append(command)
                if len(commands) == fail_at:
                    raise subprocess.CalledProcessError(1, command, stderr='submission rejected')
                return subprocess.CompletedProcess(command, 0, '{}\n'.format(100 + len(commands)), '')

            with self.assertRaises(subprocess.CalledProcessError):
                submit_workflow(plan, scheduler)
            self.assertEqual(commands[-1], ['scancel'] + [str(101 + n) for n in range(fail_at - 1)])
            self.assertNotIn('finish', plan['job_ids'])
            self.assertEqual(plan['cleanup']['returncode'], 0)
            self.assertEqual(plan['scheduler_stderr'], 'submission rejected')

    def test_node_limit_and_eight_node_32_gpu_configuration(self):
        for bags, limit, expected in [(3, 8, 1), (12, 3, 3), (32, 8, 8), (12, 1, 1)]:
            plan = self.workflow(['--num_bags', str(bags), '--max_parallel_nodes', str(limit)])
            self.assertEqual(plan['max_parallel_nodes'], expected)
            self.assertEqual(plan['max_parallel_gpus'], expected * 4)
            self.assertEqual(plan['array'], '0-{}%{}'.format((bags - 1) // 4, expected))

    def test_worker_assigns_every_bag_once_including_partial_last_node(self):
        plan = self.workflow(['--num_bags', '13'])
        bindir = self.base / 'bin'
        bindir.mkdir()
        fake = bindir / 'torchrun'
        fake.write_text('#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
        fake.chmod(0o755)
        assigned = []
        for group in range(4):
            for rank in range(4):
                env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ['PATH'],
                           SLURM_ARRAY_TASK_ID=str(group), SLURM_PROCID=str(rank),
                           PRISM_RUN_BASE=str(self.base / '101'))
                result = subprocess.run(['bash', plan['bag_worker']], env=env,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        universal_newlines=True, check=True)
                if 'No bag assigned' in result.stdout:
                    continue
                command = json.loads(result.stdout.strip().splitlines()[-1])
                assigned.append(int(command[command.index('--bag_idx') + 1]))
                self.assertEqual(command[command.index('--basePath') + 1], str(self.base / '101'))
                self.assertIn('--nproc_per_node=1', command)
                self.assertEqual(command[command.index('--batch_size') + 1], '16384')
        self.assertEqual(assigned, list(range(13)))

    def test_reference_worker_launches_one_agent_per_node(self):
        plan = self.workflow()
        bindir = self.base / 'reference_bin'
        bindir.mkdir()
        for name, body in [('torchrun', '#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n'),
                           ('scontrol', '#!/bin/bash\necho localhost\n')]:
            exe = bindir / name
            exe.write_text(body)
            exe.chmod(0o755)
        for rank in range(3):
            env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ['PATH'],
                       SLURM_PROCID=str(rank), SLURM_JOB_ID='123',
                       SLURM_JOB_NODELIST='localhost', PRISM_RUN_BASE=str(self.base / '101'))
            result = subprocess.run(['bash', plan['reference_worker']], env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    universal_newlines=True, check=True)
            command = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertIn('--nnodes=3', command)
            self.assertIn('--nproc_per_node=4', command)
            self.assertIn('--node_rank={}'.format(rank), command)
            self.assertIn('--master_addr=localhost', command)
            self.assertEqual(command[command.index('--batch_size') + 1], '1365')
            self.assertEqual(command[command.index('--basePath') + 1], str(self.base / '101'))

    def test_original_four_gpu_bag_mode_remains_available(self):
        plan = self.workflow(['--bags_per_node', '1', '--max_parallel_nodes', '8'])
        self.assertEqual(plan['array'], '0-11%8')
        self.assertEqual(plan['gpus_per_bag'], 4)
        self.assertEqual(plan['bag_batch_size'], 4096)
        self.assertIn('--nproc_per_node=4', Path(plan['bag_worker']).read_text())
        self.assertIn('--gpus-per-task=4', Path(plan['scripts']['bags']).read_text())

    def test_single_allocation_uses_one_three_node_job_and_ordered_steps(self):
        plan = self.workflow(['--single_allocation', '--qos', 'debug',
                              '--time_limit', '00:30:00', '--bag_frac', '0.25'])
        self.assertEqual(plan['mode'], 'single_allocation')
        script = Path(plan['scripts']['pipeline']).read_text()
        self.assertIn('#SBATCH --nodes=3\n', script)
        # A step cannot exceed the allocation's CPUs-per-task limit.
        self.assertIn('#SBATCH --cpus-per-task=32\n', script)
        self.assertIn('--cpus-per-task=32 --gpus-per-task=4', script)
        self.assertIn('#SBATCH --qos=debug\n', script)
        self.assertIn('#SBATCH --time=00:30:00\n', script)
        self.assertIn('--nodes=3 --ntasks=12 --ntasks-per-node=4', script)
        self.assertIn('--nodes=3 --ntasks=3 --ntasks-per-node=1', script)
        self.assertIn('reference_worker.sh', script)
        self.assertLess(script.index('STAGE reference'), script.index('STAGE bags'))
        self.assertLess(script.index('STAGE bags'), script.index('STAGE finish'))
        for path in [plan['scripts']['pipeline'], plan['bag_worker'], plan['finish_worker'],
                     plan['reference_worker']]:
            subprocess.run(['bash', '-n', path], check=True)
        commands = []

        def scheduler(command, **kwargs):
            commands.append(command)
            return subprocess.CompletedProcess(command, 0, '101\n', '')

        submit_workflow(plan, scheduler)
        self.assertEqual(len(commands), 1)
        self.assertEqual(plan['job_ids'], {'pipeline': '101'})

    def test_single_allocation_workers_cover_all_bags_without_array_environment(self):
        plan = self.workflow(['--single_allocation', '--num_bags', '13'])
        bindir = self.base / 'single_bin'
        bindir.mkdir()
        fake = bindir / 'torchrun'
        fake.write_text('#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
        fake.chmod(0o755)
        assigned = []
        for rank in range(12):
            env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ['PATH'],
                       SLURM_PROCID=str(rank), PRISM_RUN_BASE=str(self.base / '101'))
            env.pop('SLURM_ARRAY_TASK_ID', None)
            result = subprocess.run(['bash', plan['bag_worker']], env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    universal_newlines=True, check=True)
            for line in result.stdout.splitlines():
                if line.startswith('['):
                    command = json.loads(line)
                    assigned.append(int(command[command.index('--bag_idx') + 1]))
        self.assertEqual(sorted(assigned), list(range(13)))

    def test_run_directory_links_input_and_is_safe_to_reuse(self):
        run = prepare_run_directory(self.base, '123')
        self.assertEqual(run, self.base / '123')
        self.assertTrue((run / 'spikesData').is_symlink())
        self.assertTrue((run / 'spikesData/recording.spikes.npz').is_file())
        for subdir in ('prismFit', 'prismFDR', 'plots', 'logs'):
            self.assertTrue((run / subdir).is_dir())
        keep = run / 'prismFit/existing.npz'
        keep.write_text('keep')
        prepare_run_directory(self.base, '123')
        self.assertEqual(keep.read_text(), 'keep')
        with self.assertRaises(ValueError):
            prepare_run_directory(self.base, '../wrong')
        (run / 'spikesData').unlink()
        (run / 'spikesData').mkdir()
        with self.assertRaises(FileExistsError):
            prepare_run_directory(self.base, '123')

    def test_prepare_does_not_create_flat_result_directories(self):
        plan = self.workflow(['--single_allocation'])
        for subdir in ('prismFit', 'prismFDR', 'plots'):
            self.assertFalse((self.base / subdir).exists())
        script = Path(plan['scripts']['pipeline']).read_text()
        self.assertIn('export PRISM_RUN_JOB_ID="${SLURM_JOB_ID:?}"', script)
        self.assertIn('--basePath "${PRISM_RUN_BASE:?}"', Path(plan['reference_worker']).read_text())
        self.assertIn('${PRISM_RUN_BASE:?}/logs/bag_', script)
        self.assertIn('--basePath "${PRISM_RUN_BASE:?}"', Path(plan['finish_worker']).read_text())

    def test_reference_script_uses_own_job_id_and_routes_output(self):
        plan = self.workflow()
        bindir = self.base / 'mock_bin'
        bindir.mkdir()
        for name, body in [('module', '#!/bin/bash\nexit 0\n'),
                           ('torchrun', '#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n'),
                           ('srun', '#!/bin/bash\nwhile [[ "$1" == -* ]]; do shift; done\nexec "$@"\n'),
                           ('scontrol', '#!/bin/bash\necho localhost\n')]:
            exe = bindir / name
            exe.write_text(body)
            exe.chmod(0o755)
        shell_init = self.base / 'mock_shell_init.sh'
        shell_init.write_text('module() { :; }\n')
        env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ['PATH'],
                   BASH_ENV=str(shell_init), SLURM_JOB_ID='123', PRISM_RUN_JOB_ID='999',
                   SLURM_PROCID='0', SLURM_JOB_NODELIST='localhost')
        subprocess.run(['bash', plan['scripts']['reference']], env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        run = self.base / '123'
        command = json.loads((run / 'logs/reference_123_0.out').read_text().strip().splitlines()[-1])
        self.assertEqual(command[command.index('--basePath') + 1], str(run))
        self.assertEqual((run / 'workflow').resolve(), Path(plan['directory']))
        self.assertFalse((self.base / '999').exists())

    def test_existing_run_cannot_be_overwritten(self):
        self.workflow(['--runName', 'fixed'])
        with self.assertRaises(FileExistsError):
            self.workflow(['--runName', 'fixed'])


if __name__ == '__main__':
    unittest.main()

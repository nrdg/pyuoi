#!/usr/bin/env python3
"""Record Slurm state and physical GPU usage without allocating new nodes."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

NODE_PROBE = '''import json, socket, subprocess
out = {'host': socket.gethostname()}
for name, query in [('gpus', '--query-gpu=index,uuid,utilization.gpu,memory.used'),
                    ('processes', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory')]:
    p = subprocess.run(['nvidia-smi', query, '--format=csv,noheader,nounits'],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    out[name] = p.stdout.strip().splitlines()
    out[name + '_error'] = p.stderr.strip()
print(json.dumps(out))
'''


def command_result(command, runner=subprocess.run):
    result = runner(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    universal_newlines=True, timeout=20)
    return {'returncode': result.returncode, 'stdout': result.stdout.strip(),
            'stderr': result.stderr.strip()}


def sample_job(job_id, run_path, nodes, runner=subprocess.run):
    record = {'time_utc': datetime.now(timezone.utc).isoformat()}
    queue = command_result(['squeue', '-h', '-j', str(job_id), '-o', '%T'], runner)
    record['queue'] = queue
    finished = queue['returncode'] == 0 and not queue['stdout']
    if finished:
        record['accounting'] = command_result(
            ['sacct', '-j', str(job_id), '--format=JobID,State,Elapsed,ExitCode', '-n'], runner)
    elif queue['stdout'] == 'RUNNING':
        stages = [line for p in (Path(run_path) / 'logs').glob('pipeline_*.out')
                  for line in p.read_text().splitlines() if line.startswith('STAGE')]
        record['stage'] = stages[-1] if stages else 'startup or dependent stages'
        record['gpu_snapshot'] = command_result([
            'srun', '--jobid=' + str(job_id), '--overlap', '--exact',
            '--nodes=' + str(nodes), '--ntasks=' + str(nodes), '--ntasks-per-node=1',
            '--cpus-per-task=1', '--gpus-per-node=4', '--gpu-bind=none',
            'python3', '-c', NODE_PROBE], runner)
    return record, finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-id', required=True, type=int, help='Active allocation ID, not an array parent')
    parser.add_argument('--runPath', required=True, type=Path, help='Existing <basePath>/<root_job_id> directory')
    parser.add_argument('--nodes', type=int, default=3, help='Number of nodes in this allocation')
    parser.add_argument('--interval', type=float, default=30)
    parser.add_argument('--max-samples', type=int, default=120)
    args = parser.parse_args()
    if args.job_id < 1 or not 1 <= args.nodes <= 8 or args.interval <= 0 or args.max_samples < 1:
        parser.error('Require positive job ID, interval and sample count; nodes must be 1..8')
    if not args.runPath.is_dir():
        parser.error('--runPath must be an existing result directory')
    logs = args.runPath / 'logs'
    logs.mkdir(exist_ok=True)
    for index in range(args.max_samples):
        finished = False
        try:
            record, finished = sample_job(args.job_id, args.runPath, args.nodes)
        except (OSError, subprocess.TimeoutExpired) as exc:
            record = {'time_utc': datetime.now(timezone.utc).isoformat(), 'error': str(exc)}
        with (logs / 'gpu_monitor.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        if finished:
            print(record['accounting']['stdout'])
            break
        if index + 1 < args.max_samples:
            time.sleep(args.interval)


if __name__ == '__main__':
    main()

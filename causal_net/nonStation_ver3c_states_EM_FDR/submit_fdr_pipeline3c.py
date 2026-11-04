#!/usr/bin/env python3
"""Prepare or submit reference EM -> bounded FDR array -> aggregate/de-bias/QA.

The reference fit uses every GPU on the allocated whole nodes. Each bag array
task allocates one whole four-GPU node, running four one-GPU bags by default
(or one four-GPU bag). De-bias uses four GPUs on one node. The default only
writes scripts and prints the submission plan; --submit explicitly enables
sbatch. This launcher uses only the standard library; jobs load the PyTorch module.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import secrets
import shlex
import subprocess


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--basePath', required=True)
    p.add_argument('--dataName', required=True)
    p.add_argument('--time_range_sec', type=float, nargs=2, required=True)
    p.add_argument('--num_states', type=int, required=True)
    p.add_argument('--max_parallel_nodes', type=int, default=3,
                   help='Whole nodes used by the reference fit and simultaneous bag tasks (1..8)')
    p.add_argument('--bags_per_node', type=int, choices=(1, 4), default=4,
                   help='Four independent one-GPU bags (default), or one four-GPU bag per node')
    p.add_argument('--num_bags', type=int, default=12)
    p.add_argument('--runName', help='Unique output stem; defaults to dataset + UTC timestamp + random tag')
    p.add_argument('--account', default='m2043')
    p.add_argument('--qos', default='regular')
    p.add_argument('--time_limit', default='01:00:00',
                   help='Wall-time limit for each stage/array task, not their sum')
    p.add_argument('--num_em_iters', type=int, default=12)
    p.add_argument('--m_epochs', type=int, default=2)
    p.add_argument('--epochs', type=int, default=180, help='Epochs per real/null bag refit and de-bias fit')
    p.add_argument('--batch_size', type=int, default=4096,
                   help='Per-GPU de-bias batch on four GPUs; reference and bag batches scale to preserve the four-GPU global batch')
    p.add_argument('--bag_frac', type=float, default=0.8)
    p.add_argument('--num_scrambles', type=int, default=6)
    p.add_argument('--per_bag_quantile', type=float, default=0.97)
    p.add_argument('--stab_sel_thresh', type=float, default=0.7)
    p.add_argument('--decode_dwell_sec', type=float, default=0.10)
    p.add_argument('--single_allocation', action='store_true',
                   help='Run all stages inside one allocation instead of dependent jobs')
    p.add_argument('--submit', action='store_true', help='Submit the generated jobs; otherwise prepare only')
    args = p.parse_args(argv)
    if not 1 <= args.max_parallel_nodes <= 8:
        p.error('--max_parallel_nodes must be in 1..8')
    if any(getattr(args, key) < 1 for key in
           ('num_bags', 'num_states', 'm_epochs', 'epochs', 'batch_size', 'num_scrambles')):
        p.error('bag/state/epoch/batch/scramble counts must be positive')
    if args.num_em_iters <= 6:
        p.error('--num_em_iters must exceed 6 for the configured decay/pruning schedule')
    if not 0 <= args.time_range_sec[0] < args.time_range_sec[1] < float('inf'):
        p.error('--time_range_sec must be finite, nonnegative, and increasing')
    if not 0 < args.bag_frac <= 1:
        p.error('--bag_frac must be in (0, 1]')
    if not 0 < args.per_bag_quantile < 1 or not 0 < args.stab_sel_thresh <= 1:
        p.error('quantile must be in (0, 1); stability threshold must be in (0, 1]')
    if not 0 < args.decode_dwell_sec < float('inf'):
        p.error('--decode_dwell_sec must be finite and positive')
    if not re.fullmatch(r'\d+:([0-5]\d):([0-5]\d)', args.time_limit) or not any(int(part) for part in args.time_limit.split(':')):
        p.error('--time_limit must be a positive HH:MM:SS duration')
    for name in ('dataName', 'runName', 'account', 'qos'):
        value = getattr(args, name)
        if value is not None and not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', value):
            p.error('--%s must be a simple name containing letters, digits, _, ., or -' % name)
    return args


class RunPath(str):
    """Internal shell expression expanded only after the run directory is set."""


def shell_command(tokens):
    return ' '.join('"' + token + '"' if isinstance(token, RunPath)
                    else shlex.quote(str(token)) for token in tokens)


def run_setup(base, code, directory, stage, first_stage=False):
    job = '${SLURM_JOB_ID:?}' if first_stage else '${PRISM_RUN_JOB_ID:?}'
    helper = shell_command(['python3', Path(code) / 'prepare_run_directory3c.py',
                            '--basePath', base, '--workflow-path', directory])
    log = stage + '_${SLURM_JOB_ID:?}_${SLURM_ARRAY_TASK_ID:-0}'
    return '\n'.join([
        'export PRISM_RUN_JOB_ID="' + job + '"',
        'PRISM_RUN_BASE=$(' + helper + ' --job-id "$PRISM_RUN_JOB_ID")',
        'export PRISM_RUN_BASE',
        'echo "Results: $PRISM_RUN_BASE"',
        'exec >> "$PRISM_RUN_BASE/logs/' + log + '.out" 2>> "$PRISM_RUN_BASE/logs/' + log + '.err"',
    ])


def create_workflow(args):
    code = Path(__file__).resolve().parent
    base = Path(args.basePath).resolve()
    # SBATCH directives do not expand shell quotes; keep their paths unambiguous.
    if any(c.isspace() for c in str(base)):
        raise ValueError('basePath must not contain whitespace for SLURM output directives')
    spike_file = base / 'spikesData' / (args.dataName + '.spikes.npz')
    if not spike_file.is_file():
        raise FileNotFoundError(str(spike_file))
    run_name = args.runName or '{}_{}_{}'.format(
        args.dataName, datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'), secrets.token_hex(3))
    directory = base / 'workflows' / run_name
    directory.mkdir(parents=True, exist_ok=False)
    node_tasks = (args.num_bags + args.bags_per_node - 1) // args.bags_per_node
    concurrent = min(args.max_parallel_nodes, node_tasks)
    gpus_per_bag = 4 // args.bags_per_node
    bag_batch_size = args.batch_size * args.bags_per_node
    reference_nodes = concurrent
    reference_gpus = 4 * reference_nodes
    # Preserve the original four-GPU global batch when the reference fit
    # is spread over more GPUs, as is already done for the bag fits.
    reference_batch_size = max(1, int(args.batch_size * 4 / reference_gpus + 0.5))
    em_name = run_name + '_em'
    bag_name = em_name + '_fdr'
    agr_name = bag_name + '_agr'
    deb_name = agr_name + '_deb'
    launch = ['torchrun', '--standalone', '--nnodes=1', '--nproc_per_node=4']
    common = ['--basePath', RunPath('${PRISM_RUN_BASE:?}')]
    reference_command = [code / 'prism_EM_train3c.py'] + common + [
        '--dataName', args.dataName, '--fitName', em_name,
        '--time_range_sec'] + args.time_range_sec + [
        '--num_states', args.num_states, '--decode_dwell_sec', args.decode_dwell_sec,
        '--num_em_iters', args.num_em_iters, '--m_epochs', args.m_epochs,
        '--batch_size', reference_batch_size,
        '--delay_em_iter_4_lrDecay', 4, args.num_em_iters,
        '--delay_em_iter_4_ArhoMax', 6, args.num_em_iters,
        '--delay_em_iter_4_Aprune', 6]
    reference_worker = directory / 'reference_worker.sh'
    reference_worker.write_text('''#!/bin/bash
set -euo pipefail
master_addr=$(scontrol show hostnames "${{SLURM_STEP_NODELIST:-${{SLURM_JOB_NODELIST:?}}}}" | head -n 1)
master_port=$((20000 + ${{SLURM_JOB_ID:?}} % 10000))
echo "reference node_rank=${{SLURM_PROCID:?}} nodes={nodes} master=$master_addr:$master_port host=$HOSTNAME CUDA_VISIBLE_DEVICES=${{CUDA_VISIBLE_DEVICES:-unset}}"
exec torchrun --nnodes={nodes} --nproc_per_node=4 --node_rank="${{SLURM_PROCID:?}}" --master_addr="$master_addr" --master_port="$master_port" {command}
'''.format(nodes=reference_nodes, command=shell_command(reference_command)))
    reference = ['srun', '--exact', '--nodes=' + str(reference_nodes),
                 '--ntasks=' + str(reference_nodes), '--ntasks-per-node=1',
                 '--cpus-per-task=32', '--gpus-per-node=4', '--gpu-bind=none',
                 '--kill-on-bad-exit=1', 'bash', reference_worker]
    bag_launch = ['torchrun', '--standalone', '--nnodes=1',
                  '--nproc_per_node=' + str(gpus_per_bag)]
    bag = bag_launch + [code / 'prism_FDR_Bags_train3c.py'] + common + [
        '--emFitName', em_name, '--outFitName', bag_name,
        '--bag_frac', args.bag_frac, '--epochs', args.epochs,
        '--batch_size', bag_batch_size, '--num_scrambles', args.num_scrambles]
    aggregate = ['python3', code / 'prism_EM_FDR_Bags_aggregate3c.py'] + common + [
        '--dataName', bag_name, '--outAgrName', agr_name, '--num_bags', args.num_bags,
        '--per_bag_quantile', args.per_bag_quantile, '--stab_sel_thresh', args.stab_sel_thresh]
    debias = launch + [code / 'prism_deBiasFit3c.py'] + common + [
        '--fdrFitName', agr_name, '--outFitName', deb_name, '--state_mode', 'locked',
        '--decode_dwell_sec', args.decode_dwell_sec, '--m_epochs', args.epochs,
        '--batch_size', args.batch_size]
    evaluate = ['python3', code / 'prism_EM_eval3c.py'] + common + [
        '--dataName', deb_name, '-p', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l',
        '--plotFormat', 'png', '-X']
    worker = directory / 'bag_worker.sh'
    worker.write_text('''#!/bin/bash
set -euo pipefail
bag=$(( ${{SLURM_ARRAY_TASK_ID:?}} * {bags_per_node} + ${{SLURM_PROCID:?}} ))
if (( bag >= {num_bags} )); then
    echo "No bag assigned to this final-group GPU slot."
    exit 0
fi
echo "bag=$bag host=$HOSTNAME CUDA_VISIBLE_DEVICES=${{CUDA_VISIBLE_DEVICES:-unset}}"
exec {command} --bag_idx "$bag"
'''.format(bags_per_node=args.bags_per_node, num_bags=args.num_bags,
           command=shell_command(bag)))
    bag_step = ['srun', '--kill-on-bad-exit=1', '--ntasks=' + str(args.bags_per_node),
                '--cpus-per-task=' + str(32 // args.bags_per_node),
                '--gpus-per-task=' + str(gpus_per_bag),
                '--gpu-bind=single:1' if args.bags_per_node == 4 else '--gpu-bind=none',
                RunPath('--output=${PRISM_RUN_BASE:?}/logs/bag_%A_%a_task%t.out'),
                RunPath('--error=${PRISM_RUN_BASE:?}/logs/bag_%A_%a_task%t.err'),
                'bash', worker]
    bodies = {
        'reference': shell_command(reference),
        'bags': shell_command(bag_step),
        'finish': '\n'.join(shell_command(cmd) for cmd in (aggregate, debias, evaluate)),
    }
    scripts = {}
    for stage, body in bodies.items():
        logfile = 'bag_%A_%a' if stage == 'bags' else stage + '_%j'
        script = directory / (stage + '.slr')
        script.write_text('''#!/bin/bash
#SBATCH --job-name=prism_{stage}
#SBATCH --nodes={nodes}
#SBATCH --exclusive
#SBATCH --ntasks={ntasks}
#SBATCH --cpus-per-task={cpus_per_task}
#SBATCH --constraint=gpu
#SBATCH --gpus-per-node=4
#SBATCH --account={account}
#SBATCH --qos={qos}
#SBATCH --time={time_limit}
#SBATCH --licenses=scratch
#SBATCH --output={directory}/{logfile}.out
#SBATCH --error={directory}/{logfile}.err
set -euo pipefail
module load pytorch
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
cd {code}
{run_setup}
{body}
'''.format(stage=stage, account=args.account, qos=args.qos,
           time_limit=args.time_limit, directory=directory, logfile=logfile,
           code=shlex.quote(str(code)), body=body,
           run_setup=run_setup(base, code, directory, stage, first_stage=stage == 'reference'),
           nodes=reference_nodes if stage == 'reference' else 1,
           ntasks=reference_nodes if stage == 'reference' else (
               args.bags_per_node if stage == 'bags' else 1),
           cpus_per_task=32 // args.bags_per_node if stage == 'bags' else 32))
        scripts[stage] = str(script)
    plan = {
        'status': 'prepared; not submitted', 'directory': str(directory),
        'configuration': vars(args), 'code_directory': str(code), 'input_base_directory': str(base),
        'max_parallel_nodes': concurrent, 'max_parallel_gpus': 4 * concurrent,
        'array': '0-{}%{}'.format(node_tasks - 1, concurrent),
        'bags_per_node': args.bags_per_node, 'gpus_per_bag': gpus_per_bag,
        'bag_batch_size': bag_batch_size, 'bag_worker': str(worker),
        'reference_nodes': reference_nodes, 'reference_gpus': reference_gpus,
        'reference_batch_size': reference_batch_size, 'reference_worker': str(reference_worker),
        'fit_names': {'reference': em_name, 'bags': bag_name, 'aggregate': agr_name, 'debias': deb_name},
        'scripts': scripts, 'job_ids': {},
        'results_directory_template': str(base / '<slurm_job_id>'),
        'run_id_source': 'pipeline job ID' if args.single_allocation else 'reference job ID',
    }
    plan['mode'] = 'single_allocation' if args.single_allocation else 'dependent_jobs'
    if args.single_allocation:
        create_single_allocation(plan, reference, bag, (aggregate, debias, evaluate))
    write_plan(plan)
    return plan


def create_single_allocation(plan, reference, bag, finish_commands):
    config = plan['configuration']
    directory = Path(plan['directory'])
    nodes = plan['max_parallel_nodes']
    tasks = nodes * config['bags_per_node']
    worker = Path(plan['bag_worker'])
    worker.write_text('''#!/bin/bash
set -euo pipefail
for ((bag=${{SLURM_PROCID:?}}; bag<{num_bags}; bag+={tasks})); do
    echo "bag=$bag host=$HOSTNAME CUDA_VISIBLE_DEVICES=${{CUDA_VISIBLE_DEVICES:-unset}}"
    {command} --bag_idx "$bag"
done
'''.format(num_bags=config['num_bags'], tasks=tasks, command=shell_command(bag)))
    finish_worker = directory / 'finish_worker.sh'
    finish_worker.write_text('#!/bin/bash\nset -euo pipefail\n' +
                             '\n'.join(shell_command(cmd) for cmd in finish_commands) + '\n')
    one_node = ['srun', '--exact', '--nodes=1', '--ntasks=1', '--ntasks-per-node=1',
                '--cpus-per-task=32', '--gpus-per-task=4', '--gpu-bind=none', '--kill-on-bad-exit=1']
    bag_step = ['srun', '--exact', '--nodes=' + str(nodes), '--ntasks=' + str(tasks),
                '--ntasks-per-node=' + str(config['bags_per_node']),
                '--cpus-per-task=' + str(32 // config['bags_per_node']),
                '--gpus-per-task=' + str(plan['gpus_per_bag']),
                '--gpu-bind=single:1' if config['bags_per_node'] == 4 else '--gpu-bind=none',
                '--kill-on-bad-exit=1',
                RunPath('--output=${PRISM_RUN_BASE:?}/logs/bag_%j_task%t.out'),
                RunPath('--error=${PRISM_RUN_BASE:?}/logs/bag_%j_task%t.err'), 'bash', worker]
    script = directory / 'pipeline.slr'
    script.write_text('''#!/bin/bash
#SBATCH --job-name=prism_pipeline
#SBATCH --nodes={nodes}
#SBATCH --exclusive
#SBATCH --ntasks-per-node={tasks_per_node}
#SBATCH --cpus-per-task={cpus_per_task}
#SBATCH --constraint=gpu
#SBATCH --gpus-per-node=4
#SBATCH --account={account}
#SBATCH --qos={qos}
#SBATCH --time={time_limit}
#SBATCH --licenses=scratch
#SBATCH --output={directory}/pipeline_%j.out
#SBATCH --error={directory}/pipeline_%j.err
set -euo pipefail
module load pytorch
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
cd {code}
{run_setup}
SECONDS=0
echo "STAGE reference start elapsed=$SECONDS"
{reference}
echo "STAGE bags start elapsed=$SECONDS"
{bags}
echo "STAGE finish start elapsed=$SECONDS"
{finish}
echo "PIPELINE COMPLETE elapsed=$SECONDS"
'''.format(nodes=nodes, tasks_per_node=config['bags_per_node'],
           cpus_per_task=32, account=config['account'],
           qos=config['qos'], time_limit=config['time_limit'], directory=directory,
           code=shlex.quote(plan['code_directory']), reference=shell_command(reference),
           run_setup=run_setup(plan['input_base_directory'], plan['code_directory'], directory, 'pipeline', first_stage=True),
           bags=shell_command(bag_step), finish=shell_command(one_node + ['bash', finish_worker])))
    plan['stage_scripts'] = plan['scripts']
    plan['scripts'] = {'pipeline': str(script)}
    plan['finish_worker'] = str(finish_worker)


def write_plan(plan):
    (Path(plan['directory']) / 'workflow.json').write_text(json.dumps(plan, indent=2) + '\n')


def submission_commands(plan):
    s = plan['scripts']
    if plan.get('mode') == 'single_allocation':
        return [['sbatch', '--parsable', s['pipeline']]]
    return [
        ['sbatch', '--parsable', s['reference']],
        ['sbatch', '--parsable', '--dependency=afterok:<reference_job>',
         '--kill-on-invalid-dep=yes', '--export=ALL,PRISM_RUN_JOB_ID=<reference_job>', '--array=' + plan['array'], s['bags']],
        ['sbatch', '--parsable', '--dependency=afterok:<bags_array_job>',
         '--kill-on-invalid-dep=yes', '--export=ALL,PRISM_RUN_JOB_ID=<reference_job>', s['finish']],
    ]


def submit_workflow(plan, runner=None):
    runner = runner or subprocess.run
    submitted = []
    try:
        stages = ('pipeline',) if plan.get('mode') == 'single_allocation' else ('reference', 'bags', 'finish')
        for stage, command in zip(stages, submission_commands(plan)):
            command = [part.replace('<reference_job>', plan['job_ids'].get('reference', ''))
                       .replace('<bags_array_job>', plan['job_ids'].get('bags', '')) for part in command]
            result = runner(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True)
            job_id = result.stdout.strip().split(';')[0]
            if not job_id.isdigit():
                raise RuntimeError('Unexpected sbatch response: ' + result.stdout)
            submitted.append(job_id)
            plan['job_ids'][stage] = job_id
            if stage in ('reference', 'pipeline'):
                plan['results_directory'] = str(Path(plan['input_base_directory']) / job_id)
            write_plan(plan)
    except Exception as exc:
        # Avoid leaving an incomplete chain running if a later submission fails.
        if submitted:
            cleanup = runner(['scancel'] + submitted, check=False, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, universal_newlines=True)
            plan['cleanup'] = {'job_ids': submitted, 'returncode': cleanup.returncode,
                               'stderr': cleanup.stderr}
        plan['status'] = 'submission failed; inspect cleanup and job_ids'
        plan['error'] = str(exc)
        if isinstance(exc, subprocess.CalledProcessError):
            plan['scheduler_stderr'] = exc.stderr
        write_plan(plan)
        raise
    plan['status'] = 'submitted'
    write_plan(plan)


def main():
    args = parse_args()
    plan = create_workflow(args)
    if args.submit:
        submit_workflow(plan)
    print('Workflow:', plan['directory'])
    print('Status:', plan['status'])
    print('Results:', plan.get('results_directory', plan['results_directory_template']))
    print('Bag phase: up to {} whole nodes / {} GPUs; {} bags, {} bags per node'.format(
        plan['max_parallel_nodes'], plan['max_parallel_gpus'], args.num_bags, args.bags_per_node))
    print('Reference: {} whole nodes / {} GPUs, batch_size {} per GPU. Finish: one node / four GPUs.'.format(
        plan['reference_nodes'], plan['reference_gpus'], plan['reference_batch_size']))
    if args.single_allocation:
        print('All nodes reserved for one allocation; time limit applies to the whole pipeline.')
    if args.submit:
        print('Job IDs:', json.dumps(plan['job_ids']))
    else:
        for command in submission_commands(plan):
            print(shell_command(command))


if __name__ == '__main__':
    main()

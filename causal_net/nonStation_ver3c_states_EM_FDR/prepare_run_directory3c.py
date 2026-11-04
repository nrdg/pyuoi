#!/usr/bin/env python3
"""Create a job-specific result directory while reusing converted input data."""
import argparse
from pathlib import Path
import re


def prepare_run_directory(base_path, job_id, workflow_path=None):
    if not re.fullmatch(r'[0-9]+', str(job_id)):
        raise ValueError('A numeric Slurm job ID is required')
    base = Path(base_path).resolve()
    source = base / 'spikesData'
    if not source.is_dir():
        raise FileNotFoundError(str(source))
    run = base / str(job_id)
    run.mkdir(exist_ok=True)
    links = {'spikesData': source}
    if workflow_path is not None:
        links['workflow'] = Path(workflow_path).resolve()
    for name, target in links.items():
        link = run / name
        try:
            link.symlink_to(target, target_is_directory=True)
        except FileExistsError:
            if not link.is_symlink() or link.resolve() != target.resolve():
                raise FileExistsError('Refusing conflicting run link: ' + str(link))
    for name in ('prismFit', 'prismFDR', 'plots', 'logs'):
        (run / name).mkdir(exist_ok=True)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--basePath', required=True)
    parser.add_argument('--job-id', required=True)
    parser.add_argument('--workflow-path')
    args = parser.parse_args()
    print(prepare_run_directory(args.basePath, args.job_id, args.workflow_path))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Compare CPU batch assembly before/after vectorization; excludes GPU fitting."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader
from PrismEM_Workhorse3c import PairDataset, make_pair_loader
from toolbox.Util_NumpyIOv2 import read_data_npz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spikes-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bag-frac', type=float, default=0.8)
    parser.add_argument('--batch-size', type=int, default=16384)
    parser.add_argument('--num-states', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if not 0 < args.bag_frac <= 1 or min(args.batch_size, args.num_states, args.repeats) < 1:
        parser.error('Require 0 < bag-frac <= 1 and positive counts')
    data, _ = read_data_npz(args.spikes_file, verb=0)
    y = np.asarray(data['spikes'], dtype=np.float32)
    n = int((len(y) - 1) * args.bag_frac)
    if n < 1:
        parser.error('No lag pairs available at this bag fraction')
    indices = np.random.default_rng(42).choice(len(y) - 1, n, replace=False)
    yp, yc = y[indices], y[indices + 1]
    c = np.eye(args.num_states, dtype=np.float32)[indices % args.num_states]
    torch.set_num_threads(1)
    old = DataLoader(PairDataset(yp, yc, c), batch_size=args.batch_size,
                     shuffle=True, pin_memory=False, num_workers=0)
    new, _ = make_pair_loader(yp, yc, c, SimpleNamespace(batch_size=args.batch_size),
                              SimpleNamespace(is_dist=False), True)
    new.pin_memory = False
    results = {}
    for label, loader in [('row_wise', old), ('vectorized', new)]:
        elapsed = []
        for epoch in range(args.repeats + 1):
            torch.manual_seed(91 + epoch)
            start = time.perf_counter()
            rows = sum(batch[0].shape[0] for batch in loader)
            duration = time.perf_counter() - start
            assert rows == n
            if epoch:
                elapsed.append(duration)
        results[label] = {'seconds_per_epoch': elapsed,
                          'median_seconds': float(np.median(elapsed))}
    results.update(rows=n, neurons=y.shape[1], batch_size=args.batch_size,
                   paired_arrays_mib=(yp.nbytes + yc.nbytes + c.nbytes) / 2**20,
                   scope='CPU batch assembly only; one warmup; no GPU transfer or model compute',
                   speedup=results['row_wise']['median_seconds'] / results['vectorized']['median_seconds'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()

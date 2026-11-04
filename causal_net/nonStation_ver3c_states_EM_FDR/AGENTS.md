# Working on PRISM-EM 3c

Read `Usage.md`, starting at “Validated starting point for the next run”, for
current commands, the measured configuration, recovery steps and result paths.
`README.md` documents the stage CLIs and NPZ schemas.

- Keep reusable implementation, launchers, monitoring and tests in this directory.
  Do not create scratch-only variants of the trainers or preprocessing code.
- Use `submit_fdr_pipeline3c.py`; its default prepares only, `--submit` submits.
  Generated scripts in scratch `workflows/` are disposable run artifacts.
- Perlmutter allocates whole four-GPU nodes. At most two debug jobs may run
  concurrently. A three-node debug allocation has a 30-minute limit; plan for
  completion within 28 minutes. Check queue state before submission.
- Always run the reference fit on every GPU in the allocation. That is all
  whole nodes from `--max_parallel_nodes` (capped by the bag node count), four
  GPUs per node, one `torchrun` agent per node. Do not launch the reference fit
  on a single node when more nodes are allocated. Its per-GPU batch stays scaled
  so the global batch remains the original four-GPU batch. De-bias stays on one
  node and four GPUs. The default 12 bags use all 12 GPUs across three nodes.
  Verify physical GPU UUIDs, processes and utilization with
  `monitor_fdr_job3c.py`, not just CUDA device labels.
- Keep converted inputs in `<basePath>/spikesData`. After every `prep_bioexp3c.py`
  run, also generate the QA plots with `view_bioexp.py` (`-p a b c d e -X`) and
  store them in `<basePath>/preproc_plots/`, the sibling of `spikesData/`. Do not
  leave preprocessing without those plots, and do not put them in the job result
  directory. New fits, bags, fit QA plots and logs belong in
  `<basePath>/<root_job_id>/`; dependent stages share the reference job ID. For
  recovery, pass the original run directory directly to stage CLIs.
- Preserve scientific settings while optimizing. The vectorized loader must
  retain sampler order, distributed shards, partial batches and live EM states.
- Missing waveform metadata and zero selected edges are supported outcomes.
  Do not fabricate templates, force edges, or relax statistical thresholds to
  make plots nonempty.
- Run the CPU/mocked-scheduler regression commands in `Usage.md` after relevant
  changes. No GPU allocation is needed for those tests. Confirm any real job's
  Slurm exit status and final artifacts before reporting pipeline completion.

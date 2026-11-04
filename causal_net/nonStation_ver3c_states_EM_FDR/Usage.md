# User Guide: Experimental Data Processing Pipeline (`nonStation_ver3c_states_EM_FDR`)

This document describes the workflow for processing raw microelectrode array (MEA) experimental recordings into causal network reconstructions using the **PRISM-EM + FDR Bagging** framework in `nonStation_ver3c_states_EM_FDR`.

## Validated starting point for the next run

Use repository code as the source of truth. Scratch contains inputs, results,
logs, JSON manifests and disposable launcher-generated job scripts. Do not
maintain separate trainers or hand-edited launchers in scratch. The old
`2026_EM_FDR_Net_Nov3/scripts/` wrappers have been retired.

On 2026-11-03, job **60777853** completed this configuration on Perlmutter:

| Setting / stage | Value |
|---|---|
| Recording | `BioExp_261102_w0_1hz`, 113 neurons, 1799.01 seconds |
| Recording fraction | 100%, time range 0–1799.01 seconds |
| Fraction sampled per bag | 80% of lag pairs; overlapping bags, not contiguous windows |
| Model | 2 states, shared connectivity A, state-specific baseline B |
| Bag layout | 12 bags, 3 whole nodes, 4 one-GPU bags per node |
| Training | 12 EM iterations × 2 M epochs; 180 epochs per real/null refit; 6 nulls |
| Reference EM | 10m 57s |
| Parallel bag stage | 3m 01s |
| Aggregation + de-bias + QA | 48s |
| Slurm elapsed including startup | **14m 55s**, completed, exit 0 |

The run used all 12 physical GPUs during bagging. Sampled GPU utilization was
24–30%; GPU processes alone do not imply saturation. CPU batch construction
was vectorized; a separate CPU-only benchmark measured about 27× improvement
in batch assembly. Reference E-step processing still dominates total time.
These timings apply to this recording and configuration, not arbitrary sizes.

### Prepare and submit from the repository

```bash
cd /global/cfs/cdirs/mpccc/balewski/2026_UoI-VAR/causal_net/nonStation_ver3c_states_EM_FDR
basePath=/pscratch/sd/b/balewski/2026_EM_FDR_Net_Nov3
dataName=BioExp_261102_w0_1hz

# Prepare only: prints the submission plan, does not allocate GPUs.
python3 submit_fdr_pipeline3c.py \
  --basePath "$basePath" --dataName "$dataName" \
  --time_range_sec 0 1799.01 --num_states 2 \
  --num_bags 12 --max_parallel_nodes 3 --bags_per_node 4 \
  --bag_frac 0.8 --epochs 180 --num_scrambles 6 \
  --single_allocation --qos debug --time_limit 00:30:00
```

For an authorized run, use the same command with `--submit`. That invocation
prepares a new uniquely named workflow and submits it. Alternatively, execute
the printed `sbatch` command for the prepared workflow. Do not submit both.
Custom `--runName` values must be unique; omit the flag for automatic naming.

Perlmutter allocations are whole nodes, each with four GPUs. At most **two
debug jobs may run concurrently**; inspect `squeue -u "$USER"` before submitting.
Use the 30-minute Slurm limit for three-node debug jobs and plan for completion
within **28 minutes**. Always run the reference fit on every GPU in the
allocation: all whole nodes from `--max_parallel_nodes` (capped by the bag
node count), one `torchrun` agent per node, four GPUs per node. Scale the
per-GPU batch so the global batch stays at the original four-GPU value.
Final fitting uses four GPUs on one node. The bag stage uses the same nodes.
Use `--qos regular --time_limit HH:MM:SS` for a larger run, based on measured timing.

Job **60800703** checked that layout on the same recording: reference only,
3 nodes / 12 GPUs, completed in **4m 03s** (exit 0). The log reported
`rank=0/12`, the E-step took 16.3–17.6 s per EM iteration, and the fit matched
job 60780023 (`A_hat` correlation 0.999989, identical `S_hat`).

New results go to `$basePath/<pipeline_job_id>/`. In dependent-job mode (omit
`--single_allocation`), every stage uses the **reference job ID** as the root.
The launcher exports that root ID to later jobs; do not substitute an array
worker's ID. `spikesData` and `workflow` in the run directory are links to
shared inputs and the workflow manifest. Never use the top-level basePath
when evaluating a new job-specific fit.

### Monitor and verify

```bash
jobId=60777853                    # replace with the newly submitted job ID
runPath="$basePath/$jobId"
squeue -j "$jobId"
sacct -j "$jobId" --format=JobID,State,Elapsed,ExitCode

# Read-only sampling within the existing allocation; run in a persistent
# terminal/process session. It stops after completion or the sample limit.
python3 monitor_fdr_job3c.py --job-id "$jobId" --runPath "$runPath" \
  --nodes 3 --interval 30 --max-samples 120
```

The run directory is created when the job starts. Wait for it to exist before
starting the monitor. Monitor records go to `logs/gpu_monitor.jsonl`. For a
dependent-job chain, monitor an active allocation ID and its node count while
keeping `--runPath` pointed at the shared reference-job directory.

A successful run has Slurm `COMPLETED` / exit `0:0`, `PIPELINE COMPLETE` in
`logs/pipeline_<job>_0.out`, 12 bag archives in `prismFDR`, and the final
`*_em_fdr_agr_deb.prismEM.npz` in `prismFit`. QA figures are in `plots`.
Missing waveforms or fewer than nine neurons in an inferred class can skip
waveform panels j/k; that is reported explicitly. Empty selected support is a
valid outcome and must not crash de-bias or plotting.

Completed job 60777853 has 11 QA figures and 1,013 nonzero off-diagonal
connections after de-bias (512 excitatory, 501 inhibitory). Earlier
`debug5min` artifacts selected zero edges and are a different trial. Old
plots were moved to `$basePath/test1/`; do not mix them with this job's plots.

### Recover only unfinished stages

Do not repeat saved bag fits after a timeout. Read `workflow/workflow.json`
inside the result directory for the exact configuration and `fit_names`.
For aggregation, de-bias or evaluation, use the repository stage CLIs with
`--basePath "$runPath"`. See sections 5–6 for flags. Run GPU de-bias in a new
allocation, but pass the **original result directory** explicitly; the full
workflow launcher creates a new run and is not a recovery command.

### Checks before changing or rerunning the workflow

```bash
module load pytorch
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python3 -m unittest discover -s . -p 'test_*3c.py'
python3 -m unittest test_optional_waveforms
```

These tests use CPU execution and mocked scheduler commands; they submit no
jobs. The CPU batching benchmark is optional and does not measure GPU fitting:

```bash
python3 benchmark_pair_loader3c.py \
  --spikes-file "$basePath/spikesData/$dataName.spikes.npz" \
  --bag-frac 0.8 --batch-size 16384 \
  --output "$basePath/logs/batch_loader_benchmark_new.json"
```

---

## 1. Overview & Computational Environment

The pipeline extracts directed causal network connectivity from multi-channel spike trains under non-stationary network states. The workflow is optimized for execution on **NERSC Perlmutter (PM)** GPU nodes:
- **Validated layout for this 30-minute recording**: 3 whole GPU nodes, 4× NVIDIA A100 GPUs per node. The reference fit and the bags use all 12 GPUs; de-bias uses four GPUs on one node.
- **Environment Setup**: On Perlmutter, it suffices to run:
  ```bash
  module load pytorch
  ```
  This single command loads PyTorch, NumPy, Pandas, Matplotlib, and all required scientific Python libraries for the entire pipeline. No additional conda environment or package installation is needed.
- **Thread Settings**: Restrict CPU thread oversaturation before running:
  ```bash
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  ```
- **Multi-GPU Runtime**: PyTorch Distributed Data Parallel (`torchrun --standalone --nnodes=1 --nproc_per_node=4`).

---

## 2. Storage Strategy & Directory Hierarchy

To ensure high performance during model training while preventing filesystem clutter, data storage is separated into two tiers:

```
[ CFS: Long-Term Archive ]
  └── /global/cfs/cdirs/m2043/causal_inference/
        └── <sessionName>/ (Raw chip recordings, spike sorting outputs, metadata)
               │
               ▼  prep_bioexp3c.py (Format conversion & temporal binning)
[ SCRATCH: Working Directory ]
  └── /pscratch/sd/b/<user>/<project>/
        ├── spikesData/   (Preprocessed .spikes.npz & .bioExp.npz)
        ├── workflows/<runName>/ (Generated launch scripts and configuration)
        └── <root_slurm_job_id>/
              ├── spikesData -> ../spikesData
              ├── workflow -> ../workflows/<runName>
              ├── prismFit/ (Reference, aggregate, de-bias fits)
              ├── prismFDR/ (Per-bag checkpoints)
              ├── plots/    (QA figures)
              └── logs/     (Stage logs and GPU monitoring)
```

### Raw Experimental Data (CFS)
Raw recording and spike-sorting outputs reside on the Community File System (CFS):
```bash
/global/cfs/cdirs/m2043/causal_inference/
```

Directory paths within CFS follow a descriptive, hierarchical structure:
```
<cell_line>/<date_yymmdd>/<chip_id>/<assay_type>/<run_number>/<well_number>
```
*Example session path:*
```bash
/global/cfs/cdirs/m2043/causal_inference/KCL_experiment/260729/M07420/Network/000018/well005
```

Each raw session directory contains:
- `spike_times.npy`: Spike timestamps per sorted unit.
- `raw_mean_templates.npy` (optional): Mean waveform templates per unit; needed only for waveform QA plots `j` and `k`.
- `metrics_curated.xlsx` (or `quality_metrics.xlsx`): Unit quality metrics and 2D MEA coordinates (`loc_x`, `loc_y`).

### Working Data (SCRATCH)
Intermediate data, model checkpoints, and training outputs are placed on Perlmutter **SCRATCH** (`/pscratch/sd/...`):
- High I/O throughput for multi-GPU training.
- Automatic retention policy (SCRATCH autocleans older files), preventing long-term clutter on project CFS quota.

---

## 3. Step 1: Raw Data Ingestion & Preprocessing (`prep_bioexp3c.py`)

The first step converts hardware-specific recording files into standardized, NumPy-based (`.npz`, schema v2) archives optimized for causal network fitting.

### Conversion Script Example

```bash
# 1. Define CFS source and session
expPath=/global/cfs/cdirs/m2043/causal_inference/
sesN=KCL_experiment/260729/M07420/Network/000018/well005

# 2. Define an informative short name
shortN=MouseKCL_260729_w5_r18_1hz

# 3. Define scratch working directory
basePath=/pscratch/sd/b/balewski/2026_causalNet_Aug23
dataPath=${basePath}/spikesData/
mkdir -p "$dataPath"

# 4. Run preprocessing
./prep_bioexp3c.py \
  --sessionName "$sesN" \
  --dataPath "$dataPath" \
  --expPath "$expPath" \
  --freqRange 1 50 \
  --shortName "$shortN"
```

### Key Principles for Preprocessing

1. **Informative Short Name (`--shortName`)**:
   - The output file name must retain key identifiers of the raw recording:
     - Sample / cell type (e.g., `MouseKCL`)
     - Recording date (`260729`)
     - Well number (`w5`)
     - Run number (`r18`)
     - Low-frequency filter cut (`1hz`)
   - **Why this matters**: This short name propagates through model files, evaluation logs, and plot titles. It must remain unique, descriptive, and sufficiently compact to fit on multi-panel figure headers.

2. **Always Convert the Full Run**:
   - `prep_bioexp3c.py` always processes the **entire recording duration**.
   - Do **not** pre-slice data during ingestion; temporal clipping (e.g., analyzing 0–1h vs. 2–4h) is handled downstream by training and evaluation scripts (`--time_range_sec`).

3. **Dual Output Files**:
   `prep_bioexp3c.py` writes two paired NPZ files into `${dataPath}/`:
   - `<shortName>.spikes.npz`:
     Contains the binned spike-count matrix ($T \times N$) used directly by the GLM fitters.
   - `<shortName>.bioExp.npz`:
     Contains all biological and hardware metadata: unit mapping, MEA 2D coordinates (`node_positions`), firing rate distributions, waveform templates, and curated metrics.
   - **Important**: Both files are required for meaningful evaluation and visualization of network topology and physical wiring.
   - Missing `raw_mean_templates.npy` does not block conversion or fitting. Both
     archives record `waveforms_available=false`, `waveforms_unavailable_reason`,
     and the expected `waveform_source_file`. Fits inherit these fields. Evaluation
     skips waveform plots `j` and `k` with a warning; other QA plots remain available.
     A present but malformed waveform file is treated as an input error.

---

## 4. Quality Control & Exploratory Visualization

After every `prep_bioexp3c.py` run, generate the QA plots before launching GPU
training. `view_bioexp.py` writes them to `<basePath>/preproc_plots/`, the
sibling of `spikesData/`. Do not skip this step and do not store these plots
in a job result directory.

### Visualizing Experimental Features & MEA Layout (`view_bioexp.py`)
Inspect firing rate distributions, temporal stability, 2D electrode placement, and metric correlations:
```bash
./view_bioexp.py \
  --dataPath "$dataPath" \
  --dataName "$shortN" \
  -p a b c d e \
  -X
```
Figures are written to `$basePath/preproc_plots/`, not the code directory and not the job result directory.

- Available plot pages:
  - `a`: Firing rate histogram across all accepted units.
  - `b`: Population firing rate vs. time.
  - `c`: Physical 2D MEA channel layout with neuron coordinates.
  - `d`: Quality metrics distributions (amplitude, SNR, isolation).
  - `e`: Metric correlation matrix.

### Visualizing Spike Trains & Bursts (`view_spikesTrain3.py`)
Inspect raw spike trains over a specific time window:
```bash
./view_spikesTrain3.py \
  --basePath "$basePath" \
  --dataName "$shortN" \
  -m -1 \
  -T 0 60 \
  -p a b \
  -X
```
`-m -1` explicitly reads `spikesData/`. It may be omitted: the viewer uses
that directory when the named spike archive exists, otherwise it selects
`truthDale/` state 0. Use an explicit nonnegative `-m` for static simulations.
Metadata `data_type: bioExp` identifies experimental recordings: no ground
truth archive is loaded, and target/oracle state overlays are omitted.
Simulation inputs still require their corresponding truth archives. Existing
experimental NPZ files already carry this metadata; do not reconvert them.
To keep new figures with a fit, pass its job-specific directory as `--basePath`.

---

## 5. Network Reconstruction Pipeline

The core reconstruction pipeline consists of four sequential stages:

```
                  ┌──────────────────────────────────────────────┐
                  │ 1. Reference EM Fit: State Discovery        │
                  │    prism_EM_train3c.py                       │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │ 2. FDR Bagging: Locked M-Step Refits         │
                  │    prism_FDR_Bags_train3c.py (bags 0 .. 10)  │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │ 3. Bag Aggregation & Stability Selection    │
                  │    prism_EM_FDR_Bags_aggregate3c.py          │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │ 4. De-biased Support Refit                   │
                  │    prism_deBiasFit3c.py                      │
                  └──────────────────────────────────────────────┘
```

### Stage 1: Reference EM Fit (`prism_EM_train3c.py`)
Discovers discrete network states and fits initial interaction matrices.

**Selecting the Number of Latent States (`--num_states`)**:
Before training, you must decide how many discrete hidden network states you allow:
- Set `--num_states 1` for stationary network dynamics or recordings without distinct population switching.
- Set `--num_states 2` (or more) when the network alternates between non-stationary regimes (e.g. quiescent baseline vs. synchronized population bursting states).
- The state discovery in this reference EM fit determines the state sequence that is subsequently locked for the FDR bagging (`prism_FDR_Bags_train3c.py`) and de-biased refit (`prism_deBiasFit3c.py`) stages.

```bash
emFitName="${shortN}_0to1h_emReference"
numStates=2   # specify 1 for stationary, 2 for dual-state dynamics

torchrun --standalone --nnodes=1 --nproc_per_node=4 \
  ./prism_EM_train3c.py \
  --basePath "$basePath" \
  --dataName "$shortN" \
  --fitName "$emFitName" \
  --time_range_sec 0 3600 \
  --num_states "$numStates" \
  --decode_dwell_sec 0.10 \
  --num_em_iters 12 \
  --m_epochs 2 \
  --batch_size 4096 \
  --delay_em_iter_4_lrDecay 4 12 \
  --delay_em_iter_4_ArhoMax 6 12 \
  --delay_em_iter_4_Aprune 6
```
- **Output**: `${basePath}/prismFit/${emFitName}.prismEM.npz`

### Stage 2: FDR Bagging (`prism_FDR_Bags_train3c.py`)
Runs multiple training repetitions (typically 10–11 bags). Each bag fits a sub-sampled partition of the dataset (`--bag_frac 0.8`) and trains scrambled null models to calibrate false discovery rates:
```bash
fdrBagsName="${emFitName}_fdr"
numBags=11

for ((bag=0; bag<numBags; bag++)); do
    echo "Running bag $bag / $((numBags - 1))..."
    torchrun --standalone --nnodes=1 --nproc_per_node=4 \
      ./prism_FDR_Bags_train3c.py \
    \
  --basePath "$basePath" \
    \
  --emFitName "$emFitName" \
    \
  --outFitName "$fdrBagsName" \
    \
  --bag_idx "$bag" \
    \
  --bag_frac 0.8 \
    \
  --epochs 180 \
    \
  --batch_size 4096 \
    \
  --num_scrambles 6
done
```
- **Output**: `${basePath}/prismFDR/${fdrBagsName}.bag000.prismFDRbag.npz` ... `.bag010...`

### Stage 3: Bag Aggregation (`prism_EM_FDR_Bags_aggregate3c.py`)
Aggregates signal and null distributions across all bags using quantile thresholding and stability selection:
```bash
fdrAgrName="${fdrBagsName}_agr"

./prism_EM_FDR_Bags_aggregate3c.py \
  --basePath "$basePath" \
  --dataName "$fdrBagsName" \
  --outAgrName "$fdrAgrName" \
  --num_bags "$numBags" \
  --per_bag_quantile 0.97 \
  --stab_sel_thresh 0.7
```
- **Output**: `${basePath}/prismFit/${fdrAgrName}.prismEM.npz`

### Stage 4: De-biased Support Refitting (`prism_deBiasFit3c.py`)
Refits coupling coefficients on the aggregate network support without sparsity penalties to eliminate regularization shrinkage bias:
```bash
debiasFitName="${fdrAgrName}_deb"

torchrun --standalone --nnodes=1 --nproc_per_node=4 \
  ./prism_deBiasFit3c.py \
  --basePath "$basePath" \
  --fdrFitName "$fdrAgrName" \
  --outFitName "$debiasFitName" \
  --state_mode locked \
  --decode_dwell_sec 0.10 \
  --m_epochs 180 \
  --batch_size 4096
```
- **Output**: `${basePath}/prismFit/${debiasFitName}.prismEM.npz`

---

## 6. Evaluation & Multi-Page Diagnostics (`prism_EM_eval3c.py`)

After each fitting stage (EM reference, aggregated FDR, or de-biased fit), run `prism_EM_eval3c.py` to generate comprehensive multi-page diagnostic plots (typically 5–10 pages).

### Evaluation Command Example
```bash
./prism_EM_eval3c.py \
  --basePath "$basePath" \
  --dataName "$debiasFitName" \
  -p a b c d e f g h i j k \
  --plotFormat png \
  -X
```

### Plot Page Reference

| Plot Flag | Title / Description | Purpose |
|:---:|:---|:---|
| **`a`** | Fit Summary | Log-likelihood optimization curves, iteration loss, and global edge counts |
| **`b`** | Fitted $A$ Matrix | Heatmap of directed causal interactions and off-diagonal histograms |
| **`c`** | Inferred State Sequence | Latent state assignment timeline, state probabilities, and dwell times |
| **`d`** | Population Bursts | Multi-neuron firing raster with detected population burst windows |
| **`e`** | Outgoing Edge Degree | Node outgoing degree ($k_{out}$) vs. baseline neuron firing rates |
| **`f`** | 2D Spatial Connectivity | Physical MEA wiring diagram overlaying directed excitatory/inhibitory edges |
| **`g`** | FDR Bag Selection | Bag-by-bag acceptance probabilities and stability selection thresholding |
| **`h`** | Weight Distributions | Excitatory vs. inhibitory interaction weight distributions |
| **`i`** | Off-Diagonal Investigation | Detailed distribution of non-zero coupling coefficients |
| **`j`** | Excitatory Waveforms | Mean action potential waveforms for top excitatory hub neurons |
| **`k`** | Inhibitory Waveforms | Mean action potential waveforms for top inhibitory hub neurons |

Plots are saved to `${basePath}/plots/`.

---

## 7. End-to-End Execution Script (`big_fit_bags.sh`) & Batch Submission

The script `big_fit_bags.sh` encapsulates the complete reference EM $\to$ FDR bagging $\to$ aggregation $\to$ de-bias pipeline.

### Concurrent FDR bags (whole nodes, four GPUs per node)

For the November 3 recording, the suggested starting layout is **three whole
nodes / 12 GPUs with 12 bags**, running four independent one-GPU bags on each
node. Reference EM and final de-biasing each use one whole four-GPU node.
The bag stage starts after successful reference completion; aggregation and
de-biasing wait for the entire bag array to succeed.

```bash
python3 ./submit_fdr_pipeline3c.py \
  --basePath "$basePath" --dataName "$shortN" \
  --time_range_sec 0 1799.01 --num_states 2 \
  --num_bags 12 --max_parallel_nodes 3
```

This prepares scripts and prints the plan without submitting. Add `--submit`
when ready to launch a new chain. Change the time window for other recordings.
To fill eight nodes / 32 GPUs in the bag stage, use
`--num_bags 32 --max_parallel_nodes 8`. The previous one-four-GPU-bag-per-node
layout remains available with `--bags_per_node 1`.

Default single-GPU bag batches use 16384 samples, preserving the previous
four-GPU global batch of 4 x 4096. Other fit settings are retained; the new
default bag count is 12. The configuration above was validated by job 60777853;
other datasets and node counts need their own runtime measurements. `--time_limit` is the limit per stage/array task (default one hour).
Scripts, configuration and job IDs are prepared under
`$basePath/workflows/<runName>/`. At job start, fits, bags, plots and logs are
written to `$basePath/<slurm_job_id>/{prismFit,prismFDR,plots,logs}/`.
The input `spikesData` directory is linked into the run directory. A single
allocation uses its own job ID; dependent stages share the reference job ID
passed by the launcher. Preparation does not start any jobs or create these
result folders. See the README for resource and dependency details.

### Single three-node debug job

Add `--single_allocation --qos debug --time_limit 00:30:00` to reserve all
three whole nodes for one end-to-end run. For the validated November 3 configuration, use
`--time_range_sec 0 1799.01 --bag_frac 0.8 --num_bags 12 --max_parallel_nodes 3`.
Reference EM uses all 12 GPUs, 12 one-GPU bag fits run across all three
nodes, and aggregation/de-biasing/QA follow on one node. The 30-minute limit
covers the complete pipeline. Add `--submit` to submit the generated job.
The full converted recording is retained for later regular-queue fitting.

### Interactive Execution (1 Node, 4 GPUs)
For shorter windows or test runs (up to 4 hours in the interactive queue):
```bash
# Request Perlmutter interactive GPU node
salloc -q interactive -C gpu -t 4:00:00 -N 1 -A m2043

# Run pipeline on a designated time window
./big_fit_bags.sh 0to1h
```
Supported time window options: `0to1h`, `1to2h`, `2to3h`, `3to4h`, `0to2h`, `2to4h`, `0to4h`.

### Legacy single-node scripts

`big_fit_bags.sh` and `batchFitBags.slr` remain examples for the older serial
bag layout. They require editing the dataset/time window and use one node.
For new multi-node runs use `submit_fdr_pipeline3c.py` above. Historical
12–15-hour estimates predate vectorized batching and do not apply to the
validated 30-minute recording. Do not copy a long walltime from those examples
without measuring the new workload.

---

## 8. Summary Checklist for Experimental Runs

1. [ ] Load PyTorch module on PM: `module load pytorch`
2. [ ] Raw data located on CFS: `/global/cfs/cdirs/m2043/causal_inference/<sessionName>`
3. [ ] Choose a descriptive, unique short name (e.g. `MouseKCL_260729_w5_r18_1hz`).
4. [ ] Run `prep_bioexp3c.py` to write paired `.spikes.npz` and `.bioExp.npz` to SCRATCH.
5. [ ] Run `view_bioexp.py` to verify unit quality metrics and 2D spatial layout.
6. [ ] Prepare/review `submit_fdr_pipeline3c.py`; submit the authorized configuration with `--submit`, respecting whole-node and debug-job limits.
7. [ ] Verify Slurm success, final fit and QA figures under `<basePath>/<root_job_id>/`; use that directory for any later evaluation.

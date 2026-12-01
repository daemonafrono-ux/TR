# TR: Clean Multi-Task Adaptation Experiments

An independent experiment framework beside `TensorRing`. It reuses the prepared
data and pretrained T5-base assets, **not** the old project's Python modules,
Trainer subclass, vendored dependencies, experiment launchers or results.

Creating this framework does not launch an experiment. The commands below are
examples for future use. `save/` initially contains no runs.

## Environment and assets

On this server use `.venv/bin/python`. The local venv inherits the existing TR
environment's PyTorch/scientific packages and has its own official
`transformers==4.41.2` and `peft==0.10.0`. It does not modify the old environment.
Installed versions are pinned in `requirements.txt`; every run records versions
and module locations. No runtime `sys.path` injection or `LIB_BACKEND` switch.

```text
/home/xqf/projects/
  TensorRing/                 historical project, untouched
  TR/
    train.py                 single training entry for all methods
    evaluate.py              evaluate retained clean-framework checkpoints
    trcore/config.py         explicit settings and compatibility validation
    trcore/adapters.py       TR cores, groups, contractions, official LoRA
    trcore/layer_routing.py  optional task-conditioned layer-core routers
    trcore/model.py          numeric input embedding and task output routing
    trcore/data.py           NPY datasets, holdout manifests and sampler
    trcore/metrics.py        metrics and multi-task selection/early stop
    trcore/engine.py         one plain PyTorch training/evaluation loop
    tests/                   CPU-only algebra and protocol tests
    data/                    symlinks to existing prepared data/raw FD001
    models/t5-base           symlink to existing pretrained model
    save/                    symlink to /mnt/sda/ps/xqf/projects/TR/save
```

Data/model assets are treated as **read-only**. Do not edit them through the
symlinks: they are the same files used by TensorRing. New results go to the data
disk, not the historical project's `save/`. Removing/moving the source assets
will require updating the symlinks. On another machine, replace the symlinks with
real assets or set `--data-root`, `--model-path` and `--save-root`.

To provision a separate environment elsewhere, install the appropriate PyTorch
2.6 build for that device and then `python -m pip install -r requirements.txt`.
The configured setup is single-device eager FP32. Mixed precision, distributed
training, gradient checkpointing and torch.compile are deliberately not exposed.

## Methods and exact grouping

T5-base has 12 encoder and 12 decoder blocks. The matrix methods adapt all 192
linear sites: 144 attention q/k/v/o projections and 48 FFN wi/wo projections.
Each repeated same-shaped group has three trainable cores, with zero-initialized
output core and random layer/input cores. The frozen base is never detached.

| Method | Sharing argument | Groups | Meaning |
|---|---|---:|---|
| `lora16` | not applicable | 192 independent adapters | Official PEFT rank 16, alpha 32, q/k/v/o/wi/wo |
| `lora1` | not applicable | 192 independent adapters | Same sites, official PEFT rank 1, alpha 2 by default |
| `matrix_tr` | `--sharing separate` | 16 | Separate encoder-self, decoder-self, decoder-cross; FFN separate by stack |
| `matrix_tr` | `--sharing ffn_cross` | 14 | Above, but encoder/decoder wi share a group and wo share another |
| `matrix_tr` | `--sharing self_attn_cross` | 10 | Also share encoder/decoder self-attention projections |
| `matrix_tr` | `--sharing attn_cross` | 6 | All three attention kinds share per projection, plus shared wi/wo |
| `block_tr` | `--block-sharing separate` | 2 | One bypass per block; 12 encoder adapters and 12 decoder adapters grouped separately |
| `block_tr` | `--block-sharing block_cross` | 1 | All 24 block bypasses in one group |
| `sublayer_tr` | fixed by stack and role | 5 | 60 pre-norm bypasses: encoder self-attention/FFN; decoder self-attention/cross-attention/FFN |

Each sublayer returns `original_sublayer(x) + TR_adapter(x)`. The adapter reads the input before
layer norm; the frozen T5 sublayer already includes its residual. Attention caches and position
biases pass through unchanged. At rank 4 the five TR groups have 123,840 parameters together,
compared with 24,960 in the single block_cross group, before counting shared task components.

`block_tr` is `frozen_block(H_l) + adapter_l(H_l)`, spanning the entire block,
including the decoder's cross-attention and FFN. It does not replace attention,
skip the backbone, or move the residual to the end of T5.

Every run exports `adapter_groups.json` with every module path and slice index,
and `parameters.json` with every trainable tensor and its shape/count. The common
time-series projection and, in hybrid mode, regression head are trainable too.

## Compute modes

For each layer, `W[i,o] = sum(a,b,c) L[a,l,b] I[b,i,c] O[c,o,a]`.

| `--compute` | Matrix TR | Block TR | Execution |
|---|---|---|---|
| `dense` | yes | yes | Reconstruct W, then X @ W |
| `uv` | yes | yes | Exact rank-at-most-R^2 factors, (X @ U_l) @ V |
| `grouped_uv` | yes | yes | Build all U_l once per group per outer forward; reuse V |
| `icr_uv` | yes | **no** | Grouped UV elsewhere; cache X contracted with input core only for decoder cross-K/V |
| `direct` | yes | yes | Contract input, input core, layer slice and output core successively |

No SVD, rank truncation, extra parameters or approximation is introduced by any
compute mode. Floating-point order can still change training trajectories.
All caches are owned by one explicit outer forward/generate scope and cleared
in a `finally` block. They are never detached or retained across optimizer steps.
`icr_uv` corresponds to the previous grouped-plus-ICR path, not `icr_only`.

ICR cannot reuse block inputs: H_l differs between blocks. Asking for
`--method block_tr --compute icr_uv` fails; it does not silently run a different
mode. LoRA computation is provided by PEFT; `--compute` is a TR-only argument.

### Dropout fairness

Default `--cross-kv-dropout shared` applies to **both matrix TR and LoRA**:
decoder cross-K shares its adapter input dropout across layers; V shares a
separate mask. This matches the controlled 052/053 policy and makes ICR valid
with nonzero dropout. Base-path dropout is untouched. This is explicitly a
matched-dropout LoRA baseline, not entirely unmodified standard LoRA dropout.

`--cross-kv-dropout independent` restores ordinary per-adapter dropout for LoRA
and TR. With dropout > 0 it cannot be combined with ICR. Do not compare ICR/shared
against UV/independent as a pure contraction-order ablation. Block adapters have
different inputs and independent masks; cross-K/V adapter dropout is inapplicable.

## Common training protocol (`tr-clean-v1`)

- Defaults: CWRU + CMAPSS FD001 + PSM, full prepared data, batch 64/eval 128.
- `--tasks cwru xjtu-sy psm` switches to the old XJTU arrays. No downloads or
  reprocessing of the original NPY assets happens during training.
- Numeric windows `[B,T,28]` -> trainable Linear(28,768), concatenated **before**
  embedded task prompt tokens. The prompt is padded to 128, as before.
- `--output-mode hybrid` (default): CWRU/PSM use T5 text CE; RUL uses one fixed
  decoder query and a linear regression head, sigmoid output, normalized MSE.
  Scales: CMAPSS 125, XJTU 100; `--regression-weight 1` by default.
- `--output-mode text`: all tasks use T5 generation. The explicit target length
  is 6, matching the previous tokenizer's computed maximum. Too-long labels
  raise instead of silently truncating. Greedy generation, max length 10.
- Frozen pretrained T5, adapter dropout 0.1, TR rank 4/scaling 1; LoRA16 alpha32.
- Common heads use a separate deterministic initializer, independent of method.
- AdamW lr 3e-4, decay 0.01 (exclude bias/norm), betas .9/.999, epsilon 1e-8,
  gradient clipping 1, linear schedule, warmup ratio .1, no gradient accumulation.
- One validation round per epoch, save the **three lowest-scoring checkpoints**,
  load the best, then evaluate the unchanged test sets and export all predictions.
- Default maximum 100 epochs, early stop patience 10, minimum 20 epochs and
  warmup complete, significant-improvement threshold .001.
- Selection score: `max(e_task) + .1 * mean(e_task)`, with classification error
  `1 - F1`, CMAPSS `RMSE/125`, XJTU `RMSE/100`. It is not mean validation loss.
  Raw minimum chooses checkpoints; a separate significant-improvement anchor
  controls patience. `--no-early-stopping` keeps the fixed epoch budget.
- No per-step `empty_cache`, hidden teacher, auxiliary contrastive loss, experts,
  task embedding/gate, dynamic rank, embedded epoch count, or automatic job queue.

### Splits and sampling

Always use train/validation/test separation; no `legacy_test` option. Keep test
membership and order unchanged. Hold out 20% of training engines for CMAPSS and
fit normalization only on remaining engines. CWRU/PSM use class-stratified window
holdout. Their missing recording IDs/scaler provenance remain a limitation: a
clean trainer cannot certify that the original arrays are leakage-free.

Use `--split-manifest /absolute/path/to/old/validation_manifest.json` to reuse
043/053 indices and scaler. Data hashes, partition, seed, ratio and CMAPSS scaler
are validated; relocation of the data directory alone is allowed. Use
`--split-seed` if the split seed differs from the training seed.

Default `--sampling softmax_size` preserves the old task probability formula,
`softmax(task_size / total_size)`, but with a local, method-independent RNG and
shuffled task sample queues. Weighted policies define one epoch as exactly
`ceil(total_train_samples / batch_size)` full batches. They **do not** promise
one visit per sample. No tail samples are discarded when cycling a task queue.
`--sampling proportional` or `uniform` changes probabilities explicitly.
`--sampling exhaustive` visits every training sample exactly once per epoch,
shuffles homogeneous batches and keeps partial batches. No inner epoch loop.

Metrics use fixed legal CWRU classes and PSM positive-class F1. Illegal text
outputs stay illegal (not replaced by a valid class), and `invalid_rate` is
reported. Invalid/nonfinite text RUL is scored as zero with its invalid rate;
nonfinite numeric regression output/loss stops the run. Accuracy/MCC are percent;
F1 is on [0,1]; RUL errors are in original units.

These fixes change the protocol from TensorRing. Reusing assets and architecture
does **not** mean reproducing old training trajectories bit-for-bit. Run all
comparison methods here under the same new configuration, and do not merge old
and new results into one controlled comparison.

## Commands (not executed automatically)

From `/home/xqf/projects/TR`:

```bash
# Safe: validate configuration/asset existence only. No GPU/model loading.
.venv/bin/python train.py --method matrix_tr --sharing ffn_cross --compute uv --dry-run

# Future training: choose one free GPU explicitly.
.venv/bin/python train.py --method lora16 --gpu 4 --seed 7
.venv/bin/python train.py --method matrix_tr --sharing ffn_cross --compute uv --gpu 4 --seed 7
.venv/bin/python train.py --method matrix_tr --sharing separate --compute dense --gpu 4 --seed 7
.venv/bin/python train.py --method matrix_tr --sharing self_attn_cross --compute grouped_uv --gpu 4 --seed 7
.venv/bin/python train.py --method matrix_tr --sharing attn_cross --compute icr_uv --gpu 4 --seed 7
.venv/bin/python train.py --method block_tr --block-sharing separate --compute direct --gpu 4 --seed 7
.venv/bin/python train.py --method block_tr --block-sharing block_cross --compute uv --gpu 4 --seed 7

# Other common switches:
# --tasks cwru cmapss psm --output-mode hybrid --batch-size 64
# --epochs 100 --patience 10 --seed 42
# --no-early-stopping --epochs 20
# --profile-flops   (optional forward/backward profiling, only when training)

# Evaluate a retained checkpoint of this framework only:
.venv/bin/python evaluate.py --run save/RUN_DIRECTORY --checkpoint best --gpu 4

# Tiny synthetic CPU tests, not dataset training:
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest discover -s tests -v
```

Run directories are automatically numbered and timestamped. Console output is
also written to `train.log`. Each run saves configuration, command, code snapshot,
dependency versions, GPU identity, data/backbone hashes, membership/parameter
lists, task sampling counts, per-task evaluation logs, top-three checkpoint
index, final test CSVs/metrics and timing summary. `evaluate.py` writes to a new
timestamped subdirectory and never overwrites the original test results.

Checkpoints contain **trainable weights only**, plus step/epoch/validation data.
They require the unchanged pretrained backbone and matching configuration.
They support evaluation, not optimizer-state resume. Old TensorRing checkpoints
are not silently loadable because the module names/protocol changed.

Timing separates training-phase wall time from validation/saving and final test.
Training-phase time includes data/collation, forward/backward, optimizer and train
logging, with CUDA synchronization at boundaries. Report both actual steps and
per-epoch/per-step averages. GPU co-tenancy is not controlled by this framework;
startup `nvidia-smi` is only a snapshot, not proof of exclusive access.
Optional FLOPs use supported PyTorch operators only, not all operations or GPU
utilization. No speedup or accuracy claim is made before new experiments run.

## Full four-seed batch 001

`run_four_seed_comparison.py` is an external queue for this batch, not part of
the training loop. It uses the 043/048 full-training settings and original
split manifests, with independent cross-K/V dropout for all three methods.
The clean sampler and fixed-label metrics still apply. Each lane waits for its
TTT predecessor and three idle samples before starting, and rechecks the GPU
before each subsequent method. The lane's sampled GPU occupancy is saved;
other users are never preempted, and sampling does not guarantee exclusivity.

```bash
.venv/bin/python run_four_seed_comparison.py status
```

See `save/001_LoRA16_FFNcross_UV_GroupedUV_4seeds/group_config.json` for the
frozen commands and `seed*/queue_status.json` for progress. After all 12 runs,
`summary.json` records per-seed results and method-wise means and sample SDs.

## Full two-seed batch 002

`run_sublayer_comparison.py` compares ordinary UV at the sublayer and whole-block levels.
It reuses the full 001 protocol and the 001 split manifests for seeds 7 and 3407.
Each job waits for its assigned GPU to be idle (3/4/5/6); periodic GPU samples are stored
beside each launch log. Best checkpoints are selected on validation, not test.
In `save/002_SublayerTR_vs_BlockCross_UV_2seeds`, `per_seed.csv` is updated as jobs finish;
`two_seed_mean.csv` is written only after all four runs succeed. Per-epoch and per-step training
times exclude validation, checkpointing and final test; full experiment elapsed time is separate.

## Near-matched parameter budget batch 003

`run_budget_comparison.py` compares LoRA1 (alpha 2) to rank-4 `ffn_cross` grouped UV,
using 001's protocol and seed-specific split manifests. Both adapt the same 192
projections. Total trainable parameters are 428,545 vs. 443,905, including common heads.
Each seed gets one GPU (3/4/5/6) and runs both methods serially; method order is
counterbalanced. The launcher creates `save/003_LoRA1_vs_FFNcross_GroupedUV_4seeds`
and refuses to overwrite it. Results include independent test scores, parameter
and FLOP counts, training and full-run timings, and observed peak memory.
`summary.json` is written once all four pairs finish.

## Optional task-specific TR layer cores

`--task-layer-cores` applies only to `--method matrix_tr` and defaults to off.
The input/output cores and grouping stay shared. Each task receives an independent
copy of the original layer core, initialized identically without consuming extra
random numbers. Only the active batch task's layer core participates in forward,
backward and AdamW updates; inactive task cores receive no gradient or weight decay.
The task name selects a core, not a new output head. Text generation uses the same
selection through encoder/decoder and KV-cache steps. All existing compute modes
are supported, including grouped UV.

For three tasks at rank 4, ffn_cross gains 6,144 parameters: 450,049 total vs. 443,905.
This tests task-conditioned sharing, not faster arithmetic or proven novelty.
Independent task cores also have independent optimizer moments and fewer updates
per task; any gain cannot automatically be attributed to reduced gradient conflict.

Batch 004 uses `run_task_core_comparison.py`: on GPU 2, seed7 shared then task-specific,
followed by seed3407 task-specific then shared. Settings and splits match 001, with
hybrid output, batch64, maximum100 epochs and patience10. It snapshots code and
records timing, GPU co-tenancy, validation-selected checkpoints and final test
metrics in `save/004_TaskLayerCores_vs_Shared_GroupedUV_2seeds`.

## Optional layer routing and batch 005

`--layer-routing none` is the default and preserves shared TR initialization,
RNG consumption, parameter names, checkpoints and computation. For `matrix_tr`,
`--layer-routing shared_private` adds a zero-initialized task-specific layer-core
residual behind per-depth sigmoid gates (initially 0.5). `--layer-routing core_bank`
replaces the layer core with shared prototypes and task/depth softmax routing.
The default `--routing-bank-size 0` uses one prototype per group layer; a positive
size is capped at that group's depth. `--routing-temperature` must be finite and
positive (default 1). Core-bank initialization gives each anchor half the weight
and distributes half over other prototypes; with one prototype its weight is 1.
This mixes shared cores at initialization, while zero output cores still preserve
the pretrained model's initial outputs. Both schemes support all five compute
modes and exclude `--task-layer-cores`. Their implementation is isolated in
`trcore/layer_routing.py`; final best-checkpoint diagnostics go to `routing_weights.json`.

For T5-base, rank 4, `ffn_cross`, three tasks and common hybrid heads, shared-private
has 453,697 trainable parameters; core-bank has 452,545 (default size) or 447,233
(size 8), compared with the shared baseline's 443,905.

`run_layer_routing_comparison.py` provides `prepare`, `run`, `status` and `summarize`
for `save/005_LayerRouting_SharedPrivate_vs_CoreBank_UV_4seeds`. Preparation refuses
an existing directory, freezes runtime sources (including the router), copies
001's manifests byte for byte, and rejects configuration drift from each seed's
001 `ffn_cross_uv` run except locations and `layer_routing`. Bank size and temperature
therefore stay at their defaults in this batch. It starts no training.
The later `run` command supervises seeds 7/42/3407/2025 concurrently on GPUs 3/4/5/6,
with counterbalanced serial method order and three idle checks before each job.
GPU assignment can be changed at preparation with `--gpus 3 4 5 6`.

```bash
# Phase 1 inspection only; do not prepare or launch until reviewed:
.venv/bin/python run_layer_routing_comparison.py --help
CUDA_VISIBLE_DEVICES='' .venv/bin/python train.py --layer-routing shared_private --compute uv --device cpu --dry-run
CUDA_VISIBLE_DEVICES='' .venv/bin/python train.py --layer-routing core_bank --compute uv --device cpu --dry-run
```

After lane completions, summaries update `per_seed.csv`,
`paired_core_bank_uv_minus_shared_private_uv.csv` and `summary.json` with seed-wise
differences, means and sample SDs. The JSON labels partial results and includes
`reference_001_ffn_cross_uv` deltas paired by seed as a cross-batch reference;
001 is only read, and its GPU assignment and collection time differ.

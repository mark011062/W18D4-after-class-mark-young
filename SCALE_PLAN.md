SCALE_PLAN.md — DDP vs FSDP vs TP/PP Decision Tree + Evidence Plan

Context

This repository demonstrates a training loop that is intentionally scale-ready.

It supports:
- Single-process training
- Distributed training via torchrun (DDP)
- Gradient accumulation for larger effective batch sizes
- Structured logging to metrics.csv (step, loss, effective_batch_size, world_size, accum_steps)

The current model is a toy MLP. However, the decision framework below reflects how I would scale a real production model.

------------------------------------------------------------
Decision Tree — Choosing a Parallelism Strategy
------------------------------------------------------------

Step 1 — Does the model fit on a single GPU including optimizer states?

If YES:
→ Use DDP (Distributed Data Parallel)

Why:
- Lowest implementation complexity
- Strong throughput scaling when the model fits per GPU
- Easier debugging and clearer failure modes

If NO:
→ Go to Step 2

Step 2 — Does the model fit if parameters, gradients, and optimizer states are sharded?

If YES:
→ Use FSDP (Fully Sharded Data Parallel)

Why:
- Shards parameters, gradients, and optimizer states
- Solves memory pressure when DDP cannot fit the model
- Higher complexity, but clean memory scaling

If NO:
→ Go to Step 3

Step 3 — Is the model dominated by large matrix multiplications (e.g., attention / transformer layers)?

If YES:
→ Add Tensor Parallel (TP)

Why:
- Splits large linear/attention layers across GPUs
- Improves memory and compute scaling for transformer-style models

If NO:
→ Go to Step 4

Step 4 — Is the model extremely large or are activations the primary memory bottleneck?

If YES:
→ Add Pipeline Parallel (PP), often combined with TP and/or FSDP

Why:
- Splits the model into stages across GPUs
- Addresses activation memory pressure
- Introduces scheduling complexity and pipeline bubble tradeoffs

------------------------------------------------------------
Why This Repository Uses DDP
------------------------------------------------------------

For this toy MLP:
- The full model fits easily on a single GPU
- The objective is correctness and clarity of distributed scaffolding
- Gradient accumulation logic is explicitly logged and reviewable

DDP provides clean distributed behavior without unnecessary architectural complexity.

------------------------------------------------------------
Scaling Evidence Plan — What I Would Measure
------------------------------------------------------------

If this were a real scaling exercise, I would collect evidence across four categories:

A) Throughput and Utilization

1) Samples/sec (or tokens/sec) vs world_size  
   Primary indicator of scaling efficiency.

2) GPU utilization and SM occupancy  
   Confirms kernels are saturating compute rather than stalling.

3) DataLoader time vs compute time  
   Identifies input pipeline bottlenecks.

------------------------------------------------------------

B) Communication Efficiency

1) All-reduce time (DDP) or shard gather time (FSDP)  
   Scaling typically degrades when communication dominates compute.

2) Communication/compute overlap  
   Poor overlap leads to early scaling plateaus.

------------------------------------------------------------

C) Memory Behavior

1) Peak GPU memory allocated and reserved  
   Determines whether to move from DDP → FSDP or introduce activation checkpointing.

2) Activation memory vs parameter + optimizer memory  
   If activations dominate, checkpointing or pipeline parallel becomes necessary.

------------------------------------------------------------

D) Convergence and Training Stability

1) Loss curve consistency across different world_size and accum_steps  
   Ensures effective batch size changes do not destabilize training.

2) Baseline vs scaled comparison:
   - Baseline: world_size=1, accum_steps=1
   - Scaled: world_size>1 and/or accum_steps>1

   Learning rate schedule should be adjusted if effective batch size increases.

------------------------------------------------------------
Effective Batch Size (Explicitly Logged)
------------------------------------------------------------

effective_batch_size = per_process_batch_size × world_size × accum_steps

This value is logged in metrics.csv so a reviewer can verify:
- Batch scaling correctness
- Distributed consistency
- Reproducibility across runs

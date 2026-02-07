# KNOWN_ISSUES.md
Distributed Training Failure Modes and Mitigations

This is a practical summary of real distributed training problems I’m aware of, why they happen, and how this repository handles them. These are not theoretical edge cases. They are common failure modes in real-world DDP setups.

1) Deadlock or Training Hang

What it looks like
Training freezes with no error. It often happens during backward or when synchronizing metrics.

Why it happens
One rank enters a collective operation such as all-reduce while another rank does not. Conditional logic can cause different execution paths across ranks. Even a small mismatch in collective order can cause a full hang.

What I do in this repo
All ranks call collectives in the same order.
reduce_mean() runs on every rank.
File I/O is restricted to rank 0 and does not involve collectives.
If needed, I enable TORCH_DISTRIBUTED_DEBUG=DETAIL to trace issues.

Why this matters
Deadlocks are silent failures. The only reliable prevention is strict symmetry across ranks.

2) Incorrect Data Sharding or Shuffling

What it looks like
Model convergence differs from single-process training.
Scaling results do not make sense.
Training appears unstable without obvious code errors.

Why it happens
DistributedSampler is not used.
sampler.set_epoch(epoch) is forgotten, so shuffle order repeats each epoch.
Dataset partitioning is uneven across ranks.

What I do in this repo
DistributedSampler is always used in distributed mode.
sampler.set_epoch(epoch) is called every epoch.
Per-rank batch counts can be inspected during debugging.

Why this matters
Incorrect sharding does not crash training. It silently corrupts the learning signal and invalidates scaling comparisons.

3) Gradient Accumulation Errors

What it looks like
Loss explodes when accum_steps > 1.
Scaled runs behave differently from baseline.
Training diverges or slows unexpectedly.

Why it happens
Loss is not divided by accum_steps before backward().
optimizer.step() is called every microbatch instead of every N steps.
zero_grad() is called at the wrong cadence.

What I do in this repo
Loss is divided by accum_steps before backward().
optimizer.step() and zero_grad() are only called every accum_steps.
Effective batch size is logged.
Scaled runs are compared against a baseline configuration of world_size=1 and accum=1.

Why this matters
Incorrect accumulation changes optimization dynamics and breaks reproducibility.

4) NCCL or Process Group Initialization Failure

What it looks like
NCCL timeouts.
Connection errors.
Training never reaches the first step.

Why it happens
CUDA and PyTorch build mismatch.
Incorrect network interface selection.
Firewall or networking issues.
NCCL version mismatch.

What I do in this repo
Start with torchrun --standalone for local validation.
Ensure CUDA version matches the PyTorch build.
Use NCCL_DEBUG=INFO when debugging.
Test a minimal DDP script before scaling the full model.

Why this matters
Infrastructure instability can look like a model failure. Separating environment issues from training logic is critical for debugging.

5) Out of Memory at Scale

What it looks like
Training works on a single GPU but fails when increasing batch size or world_size.

Why it happens
Per-rank batch size is too large.
Activation memory dominates.
Optimizer state consumes excessive memory.
Fragmentation under high allocation pressure.

What I do in this repo
Reduce per-rank batch size and increase accum_steps.
Use activation checkpointing if necessary.
Consider FSDP if parameter or optimizer memory dominates.
Monitor peak allocated memory.

Why this matters
Memory scaling behavior is predictable if measured early. Proactive logging prevents reactive firefighting.

Conclusion

These failure modes represent realistic distributed training risks. The mitigations implemented in this repository support reproducibility, scaling correctness, and debuggability, while maintaining a clear separation between infrastructure failures and optimization issues.

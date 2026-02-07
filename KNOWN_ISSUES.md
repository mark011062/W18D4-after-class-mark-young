KNOWN_ISSUES.md — Distributed Failure Modes + Mitigations

This document outlines realistic distributed training failure modes,
their root causes, and how this repository mitigates them.

------------------------------------------------------------
1) Deadlock / Hang (Mismatched Collectives)
------------------------------------------------------------

Symptom:
- Training freezes with no explicit error.
- Typically occurs during backward pass or metric synchronization.

Root Causes:
- One rank enters an all-reduce or barrier while another rank skips it.
- Conditional logic causes only rank 0 to execute a collective.
- Divergent control flow across ranks.

Mitigations:
- Ensure all ranks execute collectives in identical order.
- In this repo:
  - reduce_mean() is called on all ranks (safe collective usage).
  - File I/O is restricted to rank 0 and does not involve collectives.
- Enable debugging when needed:
  - TORCH_DISTRIBUTED_DEBUG=DETAIL
- Add timeouts during initialization in multi-node setups.

Why this matters:
Deadlocks are silent failures. The only prevention is strict collective symmetry.

------------------------------------------------------------
2) Incorrect Shuffling / Data Duplication (DistributedSampler Misuse)
------------------------------------------------------------

Symptom:
- Convergence differs from single-process training.
- Model appears unstable or underperforms unexpectedly.
- Effective data coverage per epoch is incorrect.

Root Causes:
- Not using DistributedSampler when running DDP.
- Forgetting sampler.set_epoch(epoch), causing repeated shard order each epoch.
- Uneven dataset partitioning across ranks.

Mitigations:
- Always use DistributedSampler in distributed mode.
- Call sampler.set_epoch(epoch) every epoch (implemented in this repo).
- Validate per-rank batch counts during debugging.

Why this matters:
Incorrect sharding silently corrupts the training signal and invalidates scaling comparisons.

------------------------------------------------------------
3) Gradient Accumulation Bugs (Incorrect Scaling or Step Cadence)
------------------------------------------------------------

Symptom:
- Loss explodes when accum_steps > 1.
- Training slows significantly or diverges.
- Scaled runs behave differently than baseline.

Root Causes:
- Not dividing loss by accum_steps before backward().
- Calling optimizer.step() every microbatch instead of every N microbatches.
- Forgetting zero_grad() at correct cadence.
- Logging effective batch size incorrectly.

Mitigations:
- Divide loss by accum_steps before .backward().
- Call optimizer.step() and zero_grad() only every accum_steps.
- Log effective_batch_size explicitly.
- Compare baseline (world_size=1, accum=1) against scaled runs.

Why this matters:
Incorrect accumulation changes optimization dynamics and invalidates reproducibility.

------------------------------------------------------------
4) NCCL / Process Group Initialization Failures
------------------------------------------------------------

Symptom:
- NCCL timeouts
- Connection errors
- Process group initialization failure
- Hanging before first training step

Root Causes:
- Driver / CUDA / PyTorch build mismatch
- Incorrect network interface selection
- Firewall or networking issues
- Mixed NCCL versions

Mitigations:
- Start locally with:
  torchrun --standalone
- Verify CUDA version matches PyTorch build.
- Enable debug flags:
  - NCCL_DEBUG=INFO
  - NCCL_SOCKET_IFNAME=<interface> (if needed)
- Test minimal DDP script before scaling model.

Why this matters:
Environment instability can look like model failure when it is infrastructure failure.

------------------------------------------------------------
5) Out-of-Memory at Scale
------------------------------------------------------------

Symptom:
- OOM occurs only when increasing world_size or batch_size.
- Runs succeed single-GPU but fail distributed.

Root Causes:
- Per-rank batch size too large.
- Activations dominate memory footprint.
- Optimizer state too large for model size.
- Fragmentation under high allocation pressure.

Mitigations:
- Reduce per-rank batch size and increase accum_steps.
- Enable activation checkpointing for deep models.
- Move from DDP → FSDP when parameter/optimizer memory dominates.
- Monitor peak allocated and reserved memory.

Why this matters:
Memory scaling failure is predictable. Logging and measuring early prevents reactive firefighting.

------------------------------------------------------------
Reviewer Note
------------------------------------------------------------

Each failure mode above represents a real-world distributed training issue.
Mitigations in this repository are intentional and logged to support:

- Reproducibility
- Scaling correctness
- Debuggability
- Clear separation of infrastructure vs optimization failure

#!/usr/bin/env python3
"""
Scale-ready training loop:
- Single-process or DDP (torchrun)
- Gradient accumulation
- Writes metrics.csv (rank 0 only): step,loss,effective_batch_size,world_size,accum_steps

Run:
  python train_ddp_accum.py
  torchrun --standalone --nproc_per_node=2 train_ddp_accum.py --epochs 2

Notes:
- Uses DistributedSampler in DDP
- Calls sampler.set_epoch(epoch) for proper shuffling
- Avoids obvious sync mistakes (rank0 logging, deterministic seeds per rank)
"""

import os
import csv
import time
import math
import random
import argparse
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler


# -----------------------------
# Utilities
# -----------------------------
def is_distributed() -> bool:
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def get_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def get_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def get_local_rank() -> int:
    # torchrun sets LOCAL_RANK
    return int(os.environ.get("LOCAL_RANK", "0"))


def setup_distributed(backend: str = "nccl") -> None:
    """
    Initializes process group if launched via torchrun.
    - backend: "nccl" for GPU, "gloo" for CPU
    """
    if not is_distributed():
        return
    dist.init_process_group(backend=backend, init_method="env://")


def cleanup_distributed() -> None:
    if is_distributed() and dist.is_initialized():
        dist.destroy_process_group()


def set_seed(seed: int, rank: int) -> None:
    """Make runs reproducible (as much as possible) with per-rank seed offset."""
    seed = seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def reduce_mean(t: torch.Tensor) -> torch.Tensor:
    """All-reduce mean for logging; safe in single-process too."""
    if not (is_distributed() and dist.is_initialized()):
        return t
    t = t.clone()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    t /= get_world_size()
    return t


# -----------------------------
# Toy dataset + model
# -----------------------------
class ToyClassification(Dataset):
    """
    Simple linearly-separable-ish synthetic data.
    Not meant for SOTA—meant for verifying correctness and scale-readiness.
    """

    def __init__(self, n: int = 50_000, d: int = 32, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, d, generator=g)
        w = torch.randn(d, 1, generator=g)
        logits = self.x @ w + 0.1 * torch.randn(n, 1, generator=g)
        self.y = (logits.squeeze(1) > 0).long()

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class TinyMLP(nn.Module):
    def __init__(self, d_in: int = 32, d_hidden: int = 128, n_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------
# Config
# -----------------------------
@dataclass
class TrainCfg:
    epochs: int = 2
    batch_size: int = 64                 # per-process (per GPU) batch size
    accum_steps: int = 4                 # gradient accumulation steps
    lr: float = 1e-3
    seed: int = 1337
    data_size: int = 50_000
    dim: int = 32
    log_every: int = 20
    out_csv: str = "metrics.csv"


# -----------------------------
# Training
# -----------------------------
def train(cfg: TrainCfg) -> None:
    rank = get_rank()
    world_size = get_world_size()
    local_rank = get_local_rank()

    use_cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")

    # backend choice
    backend = "nccl" if use_cuda else "gloo"
    setup_distributed(backend=backend)

    # seed AFTER process-group init (rank known) to avoid identical dropout/shuffle across ranks
    set_seed(cfg.seed, rank)

    # dataset + sampler
    ds = ToyClassification(n=cfg.data_size, d=cfg.dim, seed=cfg.seed)
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True) if is_distributed() else None

    dl = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=0,
        pin_memory=use_cuda,
        drop_last=True,
    )

    model = TinyMLP(d_in=cfg.dim).to(device)

    # Wrap with DDP only in distributed mode
    if is_distributed():
        # device_ids only for CUDA; for CPU (gloo), omit device_ids
        if use_cuda:
            model = DDP(model, device_ids=[local_rank], output_device=local_rank)
        else:
            model = DDP(model)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()

    # Metrics CSV written by rank 0 only
    if rank == 0:
        with open(cfg.out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "loss", "effective_batch_size", "world_size", "accum_steps"])

    effective_batch_size = cfg.batch_size * world_size * cfg.accum_steps

    global_step = 0
    model.train()

    for epoch in range(cfg.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)

        opt.zero_grad(set_to_none=True)

        for i, (x, y) in enumerate(dl):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)
            loss = loss_fn(logits, y)

            # --- Gradient accumulation core logic ---
            # Scale loss so that accumulated gradient matches full-batch gradient magnitude
            loss_scaled = loss / cfg.accum_steps
            loss_scaled.backward()

            do_step = ((i + 1) % cfg.accum_steps == 0)

            if do_step:
                opt.step()
                opt.zero_grad(set_to_none=True)

            # logging (use unscaled loss for readability)
            if (global_step % cfg.log_every == 0) and do_step:
                # average loss across ranks for a cleaner single metric
                loss_mean = reduce_mean(loss.detach())
                if rank == 0:
                    with open(cfg.out_csv, "a", newline="") as f:
                        w = csv.writer(f)
                        w.writerow([global_step, float(loss_mean.item()), effective_batch_size, world_size, cfg.accum_steps])

            global_step += 1

        # Optional: sync at end of epoch so logs/printing are aligned
        if is_distributed() and dist.is_initialized():
            dist.barrier()

    if rank == 0:
        print(f"Done. Wrote {cfg.out_csv} (effective_batch_size={effective_batch_size}, world_size={world_size}, accum_steps={cfg.accum_steps})")

    cleanup_distributed()


def parse_args() -> TrainCfg:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--accum_steps", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--data_size", type=int, default=50_000)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--out_csv", type=str, default="metrics.csv")
    a = p.parse_args()
    return TrainCfg(
        epochs=a.epochs,
        batch_size=a.batch_size,
        accum_steps=a.accum_steps,
        lr=a.lr,
        seed=a.seed,
        data_size=a.data_size,
        dim=a.dim,
        log_every=a.log_every,
        out_csv=a.out_csv,
    )


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)

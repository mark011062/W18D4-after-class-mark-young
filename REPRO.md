\# REPRO.md — How to Reproduce



\## Environment

\- Python 3.10+ recommended

\- PyTorch installed (CPU or CUDA)



\## Single-process run

```bash

python train\_ddp\_accum.py --epochs 2 --batch\_size 64 --accum\_steps 4 --seed 1337




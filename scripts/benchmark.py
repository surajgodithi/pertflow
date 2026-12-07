"""Measure training throughput of several model sizes on this GPU, using random data.

Prints cells per second, peak memory, and the projected time for one pass over the dataset and
for a full training run, so you can pick a configuration before committing GPU hours.
"""

import argparse
import time

import torch

from pertflow.flow import autocast, cfm_loss
from pertflow.model import VelocityField

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--batch", type=int, default=128)
parser.add_argument("--steps", type=int, default=30, help="timed steps per configuration")
parser.add_argument("--dataset-cells", type=int, default=310_000)
parser.add_argument("--train-steps", type=int, default=150_000)
parser.add_argument("--dim", type=int, default=256)
parser.add_argument("--depth", type=int, default=6)
parser.add_argument("--compile", action="store_true")
args = parser.parse_args()

CONFIGS = [
    ("D: gene tokens, 2000 genes", 2000, {"tokenizer": "gene"}),
    ("D: gene tokens, 1000 genes", 1000, {"tokenizer": "gene"}),
    ("gene modules, K=64", 2000, {"tokenizer": "latent", "n_latent_tokens": 64}),
    ("B: K=1", 2000, {"tokenizer": "latent", "n_latent_tokens": 1}),
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(device))
n_perts, B = 2000, args.batch
table = torch.randn(n_perts, 1280).numpy()

print(f"{'configuration':<30}{'params':>9}{'cells/s':>10}{'peak GB':>9}{'epoch':>10}{'full run':>10}")
for name, n_genes, kw in CONFIGS:
    model = VelocityField(n_genes, n_perts, table, dim=args.dim, depth=args.depth, **kw).to(device)
    forward = torch.compile(model) if args.compile else model
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=device.type == "cuda")
    x0, x1 = torch.rand(B, n_genes, device=device) * 3, torch.rand(B, n_genes, device=device) * 3
    pert = torch.randint(0, n_perts, (B,), device=device)
    target = torch.randint(-1, n_genes, (B,), device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        for i in range(args.steps + 5):
            if i == 5:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                tic = time.time()
            with autocast(device, "bf16"):
                loss = cfm_loss(forward, x0, x1, pert, target, 0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
    except torch.OutOfMemoryError:
        print(f"{name:<30}  out of memory at batch {B}")
        continue
    cells_per_s = args.steps * B / (time.time() - tic)
    peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else float("nan")
    epoch_h = args.dataset_cells / cells_per_s / 3600
    run_h = args.train_steps * B / cells_per_s / 3600
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{name:<30}{params:>8.1f}M{cells_per_s:>10.0f}{peak:>9.1f}{epoch_h * 60:>8.1f}min{run_h:>9.1f}h")
    del model, forward, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

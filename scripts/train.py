"""Train the flow matching velocity field. Writes checkpoints and a JSON-lines log to run_dir."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from pertflow.baselines import cross_fitted_ridge, mean_deltas
from pertflow.data import PairedBatchSampler, ProcessedData, load_pert_embeddings
from pertflow.evaluation import evaluate, flow_predictor
from pertflow.flow import EMA, autocast, cfm_loss
from pertflow.model import build_model

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("config")
parser.add_argument("--resume", action="store_true", help="continue from run_dir/last.pt")
parser.add_argument("--steps", type=int, help="override train.steps")
args = parser.parse_args()

cfg = yaml.safe_load(Path(args.config).read_text())
tc, ec = cfg["train"], cfg["eval"]
if args.steps:
    tc["steps"] = args.steps
run_dir = Path(cfg["run_dir"])
run_dir.mkdir(parents=True, exist_ok=True)
(run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))

torch.manual_seed(tc["seed"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

data = ProcessedData(cfg["data_dir"])
table, found = load_pert_embeddings(cfg["embeddings"], data.perts)
print(f"{len(data.perts)} perturbations, embeddings found for {found.mean():.1%}")
drift = None
if cfg["model"].get("drift", "none") == "ridge":
    train_perts = data.perts_in("train")
    drift, alpha = cross_fitted_ridge(table, train_perts, mean_deltas(data, train_perts), seed=tc["seed"])
    print(f"ridge drift: alpha {alpha:g}, chosen on 5-fold cross-fitted training knockdowns")
# cond_embeddings (optional): what the network is conditioned on, when it differs from the drift's
cond_table = load_pert_embeddings(cfg["cond_embeddings"], data.perts)[0] if cfg.get("cond_embeddings") else table
model = build_model(cfg["model"], data.n_genes, len(data.perts), cond_table, drift).to(device)
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters on {device}")

ema = EMA(model, tc["ema"])
opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], betas=(0.9, 0.99), weight_decay=tc["weight_decay"],
                        fused=device.type == "cuda")


def lr_factor(step: int) -> float:
    if step < tc["warmup"]:
        return (step + 1) / tc["warmup"]
    progress = (step - tc["warmup"]) / max(1, tc["steps"] - tc["warmup"])
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
sampler = PairedBatchSampler(data, "train", tc["perts_per_batch"], tc["cells_per_pert"], device,
                             ot=tc["ot"], seed=tc["seed"])
forward = torch.compile(model) if tc.get("compile") else model

step, best = 0, -float("inf")
if args.resume and (run_dir / "last.pt").exists():
    ckpt = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    ema.load_state_dict(ckpt["ema"])
    opt.load_state_dict(ckpt["opt"])
    sched.load_state_dict(ckpt["sched"])
    step, best = ckpt["step"], ckpt["best"]
    sampler.rng = np.random.default_rng(tc["seed"] + step)
    print(f"resumed from step {step}")

val_perts = np.random.default_rng(0).permutation(data.perts_in("val"))[: ec["val_perts"]]
log = open(run_dir / "log.jsonl", "a")


def write_log(entry: dict) -> None:
    log.write(json.dumps(entry) + "\n")
    log.flush()
    print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in entry.items()), flush=True)


def save(path: Path) -> None:
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "step": step, "best": best, "config": cfg}, path)


def validate() -> dict:
    model.eval()
    with ema.applied_to(model):
        predict = flow_predictor(model, data, device, steps=ec["ode_steps"], method=ec["ode_method"], amp=tc["amp"])
        result = evaluate(data, val_perts, {"flow": predict}, max_cells=ec["cells"])
    model.train()
    return result.table[["pearson_delta", "pearson_delta_de", "mse_de", "energy_distance"]].mean().to_dict()


model.train()
batch_cells = tc["perts_per_batch"] * tc["cells_per_pert"]
# The loss stays on the GPU between log lines: reading it every step would stall the GPU queue.
tic, loss_sum = time.time(), torch.zeros((), device=device)
while step < tc["steps"]:
    x0, x1, pert, target = sampler()
    with autocast(device, tc["amp"]):
        loss = cfm_loss(forward, x0, x1, pert, target, tc["sigma"])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
    opt.step()
    sched.step()
    ema.update(model)
    step += 1
    loss_sum += loss.detach()

    if step % tc["log_every"] == 0:
        mean_loss = loss_sum.item() / tc["log_every"]
        elapsed = time.time() - tic
        if not math.isfinite(mean_loss):
            raise FloatingPointError(f"loss is {mean_loss} at step {step}; resume from the last good checkpoint")
        write_log({"step": step, "loss": mean_loss, "grad_norm": float(grad_norm),
                   "lr": sched.get_last_lr()[0], "cells_per_s": tc["log_every"] * batch_cells / elapsed})
        tic = time.time()
        loss_sum.zero_()
    if step % ec["every"] == 0 or step == tc["steps"]:
        metrics = validate()
        write_log({"step": step, **{f"val_{k}": v for k, v in metrics.items()}})
        if metrics["pearson_delta"] > best:
            best = metrics["pearson_delta"]
            save(run_dir / "best.pt")
        tic = time.time()
    if step % tc["ckpt_every"] == 0 or step == tc["steps"]:
        save(run_dir / "last.pt")
    if tc.get("keep_every") and step % tc["keep_every"] == 0:
        save(run_dir / f"step_{step}.pt")

print(f"done: best validation pearson_delta {best:.4f}")

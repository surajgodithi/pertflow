"""Score the trained flow model and the baselines on held-out knockdowns.

With --baselines-only no model is loaded, so the baselines can be scored before training:
    python scripts/evaluate.py runs/baselines --baselines-only --config configs/d2000.yaml

Writes to <run_dir>/eval_<split>/:
    per_pert.csv     one row per knockdown and method
    summary.csv      mean of each metric per method, over all knockdowns and over the strongest quarter
    deltas.npz       observed and predicted mean expression changes, for plots
    cells.npz        observed, control and predicted cells for the strongest knockdowns, for UMAPs
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from pertflow.baselines import MeanShift, RidgeOnEmbedding, mean_deltas, no_change
from pertflow.data import ProcessedData, load_pert_embeddings
from pertflow.evaluation import evaluate, flow_predictor
from pertflow.model import build_model

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run_dir")
parser.add_argument("--split", default="test")
parser.add_argument("--checkpoint", default="best.pt")
parser.add_argument("--config", help="config to read; default <run_dir>/config.yaml")
parser.add_argument("--baselines-only", action="store_true", help="skip the flow model; no checkpoint needed")
parser.add_argument("--max-cells", type=int, default=200)
parser.add_argument("--max-perts", type=int)
parser.add_argument("--ode-steps", type=int, default=20)
parser.add_argument("--ode-method", default="midpoint")
parser.add_argument("--keep-cells", type=int, default=8, help="save cells for this many of the strongest knockdowns")
args = parser.parse_args()

run_dir = Path(args.run_dir)
cfg = yaml.safe_load(Path(args.config or run_dir / "config.yaml").read_text())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data = ProcessedData(cfg["data_dir"])
emb, found = load_pert_embeddings(cfg["embeddings"], data.perts)

predictors = {}
if not args.baselines_only:
    ckpt_path = run_dir / args.checkpoint
    if not ckpt_path.exists():
        ckpt_path = run_dir / "last.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(cfg["model"], data.n_genes, len(data.perts), emb).to(device)
    model.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in ckpt["ema"].items()})
    model.eval()
    print(f"loaded EMA weights from {ckpt_path} (step {ckpt['step']})")
    predictors["flow"] = flow_predictor(model, data, device, steps=args.ode_steps, method=args.ode_method,
                                        amp=cfg["train"]["amp"])

train, val = data.perts_in("train"), data.perts_in("val")
train_deltas = mean_deltas(data, train)
ridge = RidgeOnEmbedding(emb, train, train_deltas, val, mean_deltas(data, val))
print(f"ridge alpha chosen on validation knockdowns: {ridge.alpha:g}")

predictors.update({"ridge": ridge, "mean_shift": MeanShift(train_deltas), "no_change": no_change})

perts = data.perts_in(args.split)
if args.max_perts:
    perts = np.random.default_rng(0).permutation(perts)[: args.max_perts]
effect = np.array(data.meta["effect"])
strongest = perts[np.argsort(-effect[perts])[: args.keep_cells]]
result = evaluate(data, perts, predictors, max_cells=args.max_cells, keep_cells=set(strongest.tolist()))

out = run_dir / f"eval_{args.split}"
out.mkdir(parents=True, exist_ok=True)
table = result.table
table["embedding_found"] = table["pert"].map(dict(zip(data.perts, found)))
table.to_csv(out / "per_pert.csv", index=False)

metrics = ["pearson_delta", "pearson_delta_de", "mse_de", "direction_de", "energy_distance"]
cutoff = np.quantile(effect[perts], 0.75)
summary = pd.concat({
    "all": table.groupby("method")[metrics].mean(),
    "strongest_quarter": table[table["effect"] >= cutoff].groupby("method")[metrics].mean(),
}, names=["subset"])
summary.to_csv(out / "summary.csv")
print(summary.round(4).to_string())

np.savez(out / "deltas.npz", perts=np.array([data.perts[p] for p in perts]), genes=np.array(data.genes),
         true=result.true_deltas, **{f"pred_{k}": v for k, v in result.pred_deltas.items()})
np.savez(out / "cells.npz", **{f"{pert}|{kind}": x for pert, d in result.cells.items() for kind, x in d.items()})
print(f"wrote {out}")

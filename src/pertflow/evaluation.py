"""Score predictors on held-out perturbations. A predictor maps (perturbation index, control cells)
to predicted perturbed cells; every predictor sees the same control cells for a perturbation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import torch

from .data import ProcessedData
from .flow import integrate
from .metrics import pearson, score

METRICS = ["pearson_delta", "pearson_delta_de", "mse_de", "direction_de", "energy_distance"]

Predictor = Callable[[int, np.ndarray], np.ndarray]


@dataclass
class EvalResult:
    table: pd.DataFrame
    true_deltas: np.ndarray
    pred_deltas: dict[str, np.ndarray]
    cells: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)


def evaluate(data: ProcessedData, perts: np.ndarray, predictors: dict[str, Predictor], *,
             max_cells: int = 200, seed: int = 0, k: int = 20, keep_cells: set[int] = frozenset()) -> EvalResult:
    ctrl_mean = data.control_mean
    rows, true_deltas = [], []
    pred_deltas = {name: [] for name in predictors}
    cells = {}
    for p in perts:
        rng = np.random.default_rng(seed + int(p))
        true_rows = data.cells_of(p)
        if len(true_rows) > max_cells:
            true_rows = rng.choice(true_rows, max_cells, replace=False)
        true = data.expression(true_rows)
        x0 = data.expression(rng.choice(data.control_cells, len(true), replace=False))
        true_deltas.append(true.mean(0) - ctrl_mean)
        if p in keep_cells:
            cells[data.perts[p]] = {"true": true, "control": x0}
        for name, predict in predictors.items():
            pred = predict(int(p), x0)
            pred_deltas[name].append(pred.mean(0) - ctrl_mean)
            rows.append({"pert": data.perts[p], "method": name, "effect": data.meta["effect"][p],
                         "n_cells": data.meta["n_cells"][p], **score(pred, true, ctrl_mean, data.project, k)})
            if p in keep_cells:
                cells[data.perts[p]][name] = pred
    return EvalResult(pd.DataFrame(rows), np.stack(true_deltas),
                      {n: np.stack(d) for n, d in pred_deltas.items()}, cells)


def strongest_quarter(table: pd.DataFrame) -> pd.DataFrame:
    """Rows of the knockdowns whose effect is in the top quarter of those in the table."""
    cutoff = np.quantile(table.drop_duplicates("pert")["effect"], 0.75)
    return table[table["effect"] >= cutoff]


def paired_differences(table: pd.DataFrame, reference: str = "ridge", metrics=METRICS, *,
                       n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Per-knockdown differences of each method from `reference` (method minus reference), averaged,
    with a 95% bootstrap interval over knockdowns. Pairing removes the knockdown-to-knockdown spread
    that both methods share, so these intervals are much tighter than comparing two means."""
    rng = np.random.default_rng(seed)
    rows = []
    for subset, part in {"all": table, "strongest_quarter": strongest_quarter(table)}.items():
        for metric in metrics:
            wide = part.pivot(index="pert", columns="method", values=metric)
            for method in wide.columns.drop(reference):
                diff = (wide[method] - wide[reference]).dropna().to_numpy()
                boot = diff[rng.integers(0, len(diff), (n_boot, len(diff)))].mean(1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append({"subset": subset, "metric": metric, "method": method, "reference": reference,
                             "diff": diff.mean(), "lo": lo, "hi": hi, "n": len(diff)})
    return pd.DataFrame(rows)


def split_half_ceiling(data: ProcessedData, perts: np.ndarray, *, max_cells: int = 200, n_splits: int = 20,
                       seed: int = 0, matched=(32, 64)) -> pd.DataFrame:
    """How well any predictor can score on pearson_delta, given that the observed mean change is
    itself estimated from a finite sample of cells.

    r_half      correlation of the mean changes of two random halves of the cells `evaluate` scores
                against (the same up to `max_cells` cells), averaged over `n_splits` splits
    ceiling     Spearman-Brown 2r/(1+r): the expected correlation of two independent full-size
                samples, i.e. a perfect model whose prediction carries the same sampling noise as
                the truth. Every predictor here moves a matched sample of control cells, so it pays
                that noise too; this is the realistic ceiling for pearson_delta.
    ceiling_noise_free  sqrt(ceiling): a perfect, noise-free predicted mean (no predictor here has one)
    r_<n>       split-half correlation with exactly n cells per half (NaN if there are fewer than 2n)
    """
    ctrl_mean = data.control_mean
    rows = []
    for p in perts:
        rng = np.random.default_rng(seed + int(p))
        cells = data.cells_of(p)
        if len(cells) > max_cells:
            cells = rng.choice(cells, max_cells, replace=False)  # the same draw evaluate() makes
        x = data.expression(cells) - ctrl_mean

        def half_r(n_half: int, pool: np.ndarray) -> float:
            rs = []
            for _ in range(n_splits):
                perm = rng.permutation(len(pool))
                rs.append(pearson(pool[perm[:n_half]].mean(0), pool[perm[n_half:2 * n_half]].mean(0)))
            return float(np.mean(rs))

        r = half_r(len(x) // 2, x)
        row = {"pert": data.perts[p], "effect": data.meta["effect"][p], "n_cells": len(x), "r_half": r}
        r_pos = max(r, 0.0)
        row["ceiling"] = 2 * r_pos / (1 + r_pos)
        row["ceiling_noise_free"] = np.sqrt(row["ceiling"])
        all_cells = data.cells_of(p)
        for n in matched:
            row[f"r_{n}"] = half_r(n, data.expression(all_cells) - ctrl_mean) if len(all_cells) >= 2 * n else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def flow_predictor(model: torch.nn.Module, data: ProcessedData, device: torch.device, *,
                   steps: int = 10, method: str = "midpoint", amp: str | None = "bf16") -> Predictor:
    target = torch.as_tensor(data.target_gene_idx, device=device, dtype=torch.long)

    def predict(pert: int, x0: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(x0).to(device)
        p = torch.full((len(x),), pert, device=device, dtype=torch.long)
        return integrate(model, x, p, target[p], steps=steps, method=method, amp=amp).cpu().numpy()

    return predict

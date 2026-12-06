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
from .metrics import score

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


def flow_predictor(model: torch.nn.Module, data: ProcessedData, device: torch.device, *,
                   steps: int = 10, method: str = "midpoint", amp: str | None = "bf16") -> Predictor:
    target = torch.as_tensor(data.target_gene_idx, device=device, dtype=torch.long)

    def predict(pert: int, x0: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(x0).to(device)
        p = torch.full((len(x),), pert, device=device, dtype=torch.long)
        return integrate(model, x, p, target[p], steps=steps, method=method, amp=amp).cpu().numpy()

    return predict

"""Metrics comparing a predicted population of perturbed cells with the observed one."""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.spatial.distance import cdist


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 0 else float("nan")


def top_de_genes(true_mean: np.ndarray, ctrl_mean: np.ndarray, k: int) -> np.ndarray:
    """The k genes whose mean expression the perturbation changes most."""
    return np.argsort(-np.abs(true_mean - ctrl_mean))[:k]


def energy_distance(A: np.ndarray, B: np.ndarray) -> float:
    return float(2 * cdist(A, B).mean() - cdist(A, A).mean() - cdist(B, B).mean())


def score(pred: np.ndarray, true: np.ndarray, ctrl_mean: np.ndarray,
          project: Callable[[np.ndarray], np.ndarray], k: int = 20) -> dict[str, float]:
    """
    pearson_delta     correlation of predicted and observed mean change over all genes
    pearson_delta_de  the same over the k most-changed genes
    mse_de            squared error of the mean on the k most-changed genes
    direction_de      fraction of the k most-changed genes whose direction of change is right
    energy_distance   distance between predicted and observed cell populations in PCA space
    """
    pred_mean, true_mean = pred.mean(0), true.mean(0)
    de = top_de_genes(true_mean, ctrl_mean, k)
    dp, dt = pred_mean - ctrl_mean, true_mean - ctrl_mean
    return {
        "pearson_delta": pearson(dp, dt),
        "pearson_delta_de": pearson(dp[de], dt[de]),
        "mse_de": float(np.mean((pred_mean[de] - true_mean[de]) ** 2)),
        "direction_de": float(np.mean(np.sign(dp[de]) == np.sign(dt[de]))),
        "energy_distance": energy_distance(project(pred), project(true)),
    }

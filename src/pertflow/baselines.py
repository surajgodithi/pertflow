"""Simple baselines. Each predicts a mean change in expression, applied to every control cell.

no_change   predict the control population unchanged
mean_shift  add the average change over all training knockdowns
ridge       ridge regression from the knocked-down gene's ESM2 embedding to its mean change;
            the linear baseline that deep perturbation models are often unable to beat
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from .data import ProcessedData
from .metrics import pearson


def mean_deltas(data: ProcessedData, perts: np.ndarray) -> np.ndarray:
    return np.stack([data.mean_delta(p) for p in perts])


class MeanShift:
    def __init__(self, train_deltas: np.ndarray):
        self.delta = train_deltas.mean(0)

    def __call__(self, pert: int, x0: np.ndarray) -> np.ndarray:
        return np.clip(x0 + self.delta, 0, None)


class RidgeOnEmbedding:
    def __init__(self, emb: np.ndarray, train_perts: np.ndarray, train_deltas: np.ndarray,
                 val_perts: np.ndarray, val_deltas: np.ndarray, alphas=(1, 10, 100, 1e3, 1e4, 1e5)):
        self.mu, self.sd = emb[train_perts].mean(0), emb[train_perts].std(0) + 1e-6
        self.emb = (emb - self.mu) / self.sd
        best = -np.inf
        for alpha in alphas:
            model = Ridge(alpha=alpha).fit(self.emb[train_perts], train_deltas)
            pred = model.predict(self.emb[val_perts])
            r = np.nanmean([pearson(p, t) for p, t in zip(pred, val_deltas)]) if len(val_perts) else 0.0
            if r > best:
                best, self.alpha, self.model = r, alpha, model

    def __call__(self, pert: int, x0: np.ndarray) -> np.ndarray:
        return np.clip(x0 + self.model.predict(self.emb[[pert]])[0], 0, None)


def no_change(pert: int, x0: np.ndarray) -> np.ndarray:
    return x0

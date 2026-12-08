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


def cross_fitted_ridge(emb: np.ndarray, train_perts: np.ndarray, train_deltas: np.ndarray, *, n_folds: int = 5,
                       alphas=(1, 10, 100, 1e3, 1e4, 1e5), seed: int = 0) -> tuple[np.ndarray, float]:
    """Ridge-predicted mean change for every perturbation, as a table (n_perts x n_genes) used as the
    flow's fixed drift. A training knockdown's row comes from a ridge fit on the other folds, so it
    carries ridge's real out-of-sample error for the flow to learn to correct; every other row comes
    from a fit on all training knockdowns. Alpha is chosen on the out-of-fold predictions, so no
    validation knockdown is used. Returns the table and the chosen alpha."""
    mu, sd = emb[train_perts].mean(0), emb[train_perts].std(0) + 1e-6
    z = (emb - mu) / sd
    folds = np.array_split(np.random.default_rng(seed).permutation(len(train_perts)), n_folds)

    def out_of_fold(alpha: float) -> np.ndarray:
        pred = np.empty_like(train_deltas)
        for held in folds:
            fit = np.setdiff1d(np.arange(len(train_perts)), held)
            pred[held] = Ridge(alpha=alpha).fit(z[train_perts[fit]], train_deltas[fit]).predict(z[train_perts[held]])
        return pred

    best = -np.inf
    for alpha in alphas:
        pred = out_of_fold(alpha)
        r = np.nanmean([pearson(p, t) for p, t in zip(pred, train_deltas)])
        if r > best:
            best, best_alpha, best_pred = r, alpha, pred

    table = Ridge(alpha=best_alpha).fit(z[train_perts], train_deltas).predict(z).astype(np.float32)
    table[train_perts] = best_pred
    return table, best_alpha

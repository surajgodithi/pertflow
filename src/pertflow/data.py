"""Turn a Perturb-seq AnnData file into dense arrays, and serve paired training batches.

A processed directory holds:
    X.npy            float16 (cells, genes)  log-normalised expression of the selected genes
    pca.npy          float32 (cells, n_pcs)  PCA coordinates, used for OT pairing and energy distance
    cell_pert.npy    int32   (cells,)        index into meta["perts"], -1 for control cells
    target_expr.npy  float32 (cells,)        each cell's expression of its own target gene, over all
                                             measured genes (NaN for controls or unmeasured targets)
    pca_model.npz                            PCA mean, components, explained variance ratio
    obs.csv                                  per-cell label and QC columns for exploration
    meta.json                                genes, perturbations, splits and summary statistics
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

CONTROL_LABELS = {"control", "non-targeting", "non_targeting", "ctrl", "nontargeting"}
PERT_COLUMNS = ["perturbation", "gene", "target_gene", "gene_target", "guide_target", "condition"]
SYMBOL_COLUMNS = ["gene_symbols", "gene_symbol", "gene_name", "gene_names", "symbol"]
QC_COLUMNS = ["gem_group", "UMI_count", "ncounts", "ngenes", "percent_mito", "total_counts", "n_genes_by_counts"]


def preprocess(
    h5ad_path: str | Path,
    out_dir: str | Path,
    *,
    n_genes: int = 2000,
    n_pcs: int = 50,
    min_cells: int = 50,
    val_frac: float = 0.1,
    test_frac: float = 0.2,
    seed: int = 0,
    pert_col: str | None = None,
    control_label: str | None = None,
    max_pca_fit_cells: int = 100_000,
) -> dict:
    import anndata as ad
    import scanpy as sc
    import scipy.sparse as sp
    from sklearn.decomposition import PCA

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    adata = ad.read_h5ad(h5ad_path)
    _use_gene_symbols(adata)
    pert_col = pert_col or _guess_pert_col(adata.obs)
    labels = adata.obs[pert_col].astype(str).to_numpy()
    control_label = control_label or _guess_control_label(labels)
    print(f"{adata.n_obs} cells, {adata.n_vars} genes; perturbation column '{pert_col}', control '{control_label}'")

    keep = _single_perturbation_mask(adata.obs, labels, control_label)
    counts = pd.Series(labels[keep]).value_counts()
    enough = set(counts[counts >= min_cells].index) | {control_label}
    keep &= np.isin(labels, list(enough))
    adata = adata[keep].copy()
    labels = labels[keep]
    print(f"kept {adata.n_obs} cells after dropping combinations, missing labels and perturbations with < {min_cells} cells")

    if _looks_like_counts(adata.X):
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    target_expr, target_ctrl_mean = _own_target_expression(adata, labels, control_label)

    sc.pp.highly_variable_genes(adata, n_top_genes=n_genes, flavor="seurat")
    adata = adata[:, adata.var["highly_variable"].to_numpy()].copy()
    X = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    X = X.astype(np.float32)
    genes = adata.var_names.tolist()

    perts = sorted(set(labels) - {control_label})
    pert_index = {p: i for i, p in enumerate(perts)}
    cell_pert = np.array([pert_index.get(l, -1) for l in labels], dtype=np.int32)

    order = rng.permutation(len(perts))
    n_test, n_val = round(test_frac * len(perts)), round(val_frac * len(perts))
    split = np.array(["train"] * len(perts), dtype=object)
    split[order[:n_test]] = "test"
    split[order[n_test : n_test + n_val]] = "val"

    train_ids = np.where(split == "train")[0]
    fit_rows = np.where((cell_pert == -1) | np.isin(cell_pert, train_ids))[0]
    if len(fit_rows) > max_pca_fit_cells:
        fit_rows = rng.choice(fit_rows, max_pca_fit_cells, replace=False)
    pca = PCA(n_components=n_pcs, svd_solver="randomized", random_state=seed).fit(X[fit_rows])
    Z = pca.transform(X).astype(np.float32)

    ctrl_mean = X[cell_pert == -1].mean(0)
    n_cells, effect = [], []
    for i in range(len(perts)):
        rows = cell_pert == i
        n_cells.append(int(rows.sum()))
        effect.append(float(np.linalg.norm(X[rows].mean(0) - ctrl_mean)))

    gene_index = {g: i for i, g in enumerate(genes)}
    meta = {
        "genes": genes,
        "perts": perts,
        "split": split.tolist(),
        "n_cells": n_cells,
        "effect": effect,
        "target_gene_idx": [gene_index.get(p, -1) for p in perts],
        "target_ctrl_mean": [target_ctrl_mean.get(p) for p in perts],
        "control_label": control_label,
        "pert_col": pert_col,
        "n_control": int((cell_pert == -1).sum()),
        "params": {
            "source": str(h5ad_path), "n_genes": n_genes, "n_pcs": n_pcs, "min_cells": min_cells,
            "val_frac": val_frac, "test_frac": test_frac, "seed": seed,
        },
    }

    np.save(out / "X.npy", X.astype(np.float16))
    np.save(out / "pca.npy", Z)
    np.save(out / "cell_pert.npy", cell_pert)
    np.save(out / "target_expr.npy", target_expr)
    np.savez(out / "pca_model.npz", mean=pca.mean_.astype(np.float32),
             components=pca.components_.astype(np.float32),
             explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32))
    obs = adata.obs[[c for c in QC_COLUMNS if c in adata.obs]].copy()
    obs.insert(0, "perturbation", labels)
    obs.to_csv(out / "obs.csv")
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"wrote {out}: {X.shape[0]} cells x {X.shape[1]} genes, {len(perts)} perturbations "
          f"({(split == 'train').sum()} train / {(split == 'val').sum()} val / {(split == 'test').sum()} test)")
    return meta


def _use_gene_symbols(adata) -> None:
    names = adata.var_names.astype(str)
    if np.mean([n.startswith("ENSG") for n in names[:200]]) > 0.5:
        for col in SYMBOL_COLUMNS:
            if col in adata.var:
                adata.var_names = adata.var[col].astype(str).to_numpy()
                break
    adata.var_names_make_unique()


def _guess_pert_col(obs: pd.DataFrame) -> str:
    for col in PERT_COLUMNS:
        if col in obs:
            return col
    raise ValueError(f"no perturbation column found among {PERT_COLUMNS}; pass --pert-col. Columns: {list(obs)}")


def _guess_control_label(labels: np.ndarray) -> str:
    for label in pd.unique(labels):
        if label.lower() in CONTROL_LABELS:
            return label
    raise ValueError("no control label found; pass --control-label")


def _single_perturbation_mask(obs: pd.DataFrame, labels: np.ndarray, control_label: str) -> np.ndarray:
    missing = np.isin(labels, ["nan", "None", ""])
    if "nperts" in obs:
        single = obs["nperts"].fillna(99).to_numpy() <= 1
    else:
        single = ~pd.Series(labels).str.contains(r"[+_|]", regex=True).to_numpy() | (labels == control_label)
    return single & ~missing


def _looks_like_counts(X) -> bool:
    import scipy.sparse as sp

    block = X[: min(1000, X.shape[0])]
    values = block.data if sp.issparse(block) else np.asarray(block).ravel()
    return values.size > 0 and np.allclose(values, np.round(values)) and values.max() > 20


def _own_target_expression(adata, labels: np.ndarray, control_label: str) -> tuple[np.ndarray, dict]:
    """Expression of each cell's own target gene, and the control mean of every measured target."""
    import scipy.sparse as sp

    gene_index = {g: i for i, g in enumerate(adata.var_names)}
    cols = np.array([gene_index.get(l, -1) for l in labels])
    cols[labels == control_label] = -1
    out = np.full(len(labels), np.nan, dtype=np.float32)
    rows = np.where(cols >= 0)[0]
    if len(rows):
        out[rows] = np.asarray(adata.X[rows, cols[rows]]).ravel()

    targets = sorted({l for l in labels if l in gene_index and l != control_label})
    ctrl = adata.X[labels == control_label][:, [gene_index[t] for t in targets]]
    ctrl_mean = np.asarray(ctrl.mean(0)).ravel() if sp.issparse(ctrl) else ctrl.mean(0)
    return out, {t: float(m) for t, m in zip(targets, ctrl_mean)}


class ProcessedData:
    def __init__(self, path: str | Path):
        self.dir = Path(path)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.X = np.load(self.dir / "X.npy", mmap_mode="r")
        self.pca = np.load(self.dir / "pca.npy")
        self.cell_pert = np.load(self.dir / "cell_pert.npy")
        pca_model = np.load(self.dir / "pca_model.npz")
        self.pca_mean = pca_model["mean"]
        self.pca_components = pca_model["components"]
        self.pca_variance_ratio = pca_model["explained_variance_ratio"]
        self.genes: list[str] = self.meta["genes"]
        self.perts: list[str] = self.meta["perts"]
        self.split = np.array(self.meta["split"])
        self.target_gene_idx = np.array(self.meta["target_gene_idx"])

        order = np.argsort(self.cell_pert, kind="stable")
        sorted_ids = self.cell_pert[order]
        ids = np.arange(-1, len(self.perts))
        starts = np.searchsorted(sorted_ids, ids, side="left")
        ends = np.searchsorted(sorted_ids, ids, side="right")
        self._cells = {int(i): order[s:e] for i, s, e in zip(ids, starts, ends)}
        self._control_mean = None

    @property
    def n_genes(self) -> int:
        return len(self.genes)

    @property
    def control_cells(self) -> np.ndarray:
        return self._cells[-1]

    @property
    def control_mean(self) -> np.ndarray:
        if self._control_mean is None:
            self._control_mean = self.expression(self.control_cells).mean(0)
        return self._control_mean

    def cells_of(self, pert: int) -> np.ndarray:
        return self._cells[int(pert)]

    def perts_in(self, split: str) -> np.ndarray:
        return np.where(self.split == split)[0]

    def expression(self, rows: np.ndarray) -> np.ndarray:
        """Rows of X as float32, in the order given."""
        rows = np.asarray(rows)
        order = np.argsort(rows)
        out = np.empty((len(rows), self.n_genes), dtype=np.float32)
        out[order] = self.X[rows[order]]
        return out

    def mean_delta(self, pert: int) -> np.ndarray:
        return self.expression(self.cells_of(pert)).mean(0) - self.control_mean

    def project(self, X: np.ndarray) -> np.ndarray:
        return (X - self.pca_mean) @ self.pca_components.T


def load_pert_embeddings(path: str | Path, perts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings aligned to `perts`; genes the file lacks get a zero row and found=False."""
    f = np.load(path, allow_pickle=True)
    index = {str(n): i for i, n in enumerate(f["names"])}
    emb = np.zeros((len(perts), f["emb"].shape[1]), dtype=np.float32)
    found = np.zeros(len(perts), dtype=bool)
    for i, p in enumerate(perts):
        j = index.get(p)
        if j is not None and f["found"][j]:
            emb[i], found[i] = f["emb"][j], True
    return emb, found


class PairedBatchSampler:
    """Batches of `perts_per_batch` perturbations x `cells_per_pert` cells, each perturbed cell
    paired with a control cell. With ot=True the pairing inside each perturbation is the exact
    optimal assignment under squared distance in PCA space; otherwise it is random.

    Holds the whole expression matrix on `device` (310k cells x 2000 genes is about 1.2 GB in fp16).
    """

    def __init__(self, data: ProcessedData, split: str, perts_per_batch: int, cells_per_pert: int,
                 device: torch.device, ot: bool = True, seed: int = 0):
        self.n_perts, self.n_cells, self.ot, self.device = perts_per_batch, cells_per_pert, ot, device
        self.rng = np.random.default_rng(seed)
        self.perts = data.perts_in(split)
        self.pert_cells = [data.cells_of(p) for p in self.perts]
        self.ctrl = data.control_cells
        self.X = torch.from_numpy(np.array(data.X)).to(device)
        self.Z = torch.from_numpy(data.pca).to(device)
        self.target = torch.as_tensor(data.target_gene_idx, device=device, dtype=torch.long)

    def __call__(self):
        P, n = self.n_perts, self.n_cells
        chosen = self.rng.choice(len(self.perts), P, replace=len(self.perts) < P)
        i1 = np.concatenate([self.pert_cells[c][self.rng.integers(0, len(self.pert_cells[c]), n)] for c in chosen])
        i0 = self.ctrl[self.rng.integers(0, len(self.ctrl), P * n)]
        if self.ot:
            i0 = self._ot_reorder(i0, i1)
        pert = torch.as_tensor(np.repeat(self.perts[chosen], n), device=self.device, dtype=torch.long)
        x0 = self.X[torch.as_tensor(i0, device=self.device)].float()
        x1 = self.X[torch.as_tensor(i1, device=self.device)].float()
        return x0, x1, pert, self.target[pert]

    def _ot_reorder(self, i0: np.ndarray, i1: np.ndarray) -> np.ndarray:
        P, n = self.n_perts, self.n_cells
        z0 = self.Z[torch.as_tensor(i0, device=self.device)].view(P, n, -1)
        z1 = self.Z[torch.as_tensor(i1, device=self.device)].view(P, n, -1)
        cost = torch.cdist(z0, z1).pow(2).cpu().numpy()
        out = i0.reshape(P, n).copy()
        for k in range(P):
            rows, cols = linear_sum_assignment(cost[k])
            perm = np.empty(n, dtype=np.int64)
            perm[cols] = rows
            out[k] = out[k][perm]
        return out.ravel()

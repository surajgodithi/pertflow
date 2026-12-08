"""Draw the report figures from evaluation outputs that already exist; nothing is rescored.

Test figures (the final model against the baselines on the 366 test knockdowns):
    test_scores.png        absolute scores of every method, all knockdowns and the strongest quarter
    test_vs_ridge.png      flow minus ridge on STRING, 95% intervals, headline and partner split
    test_by_strength.png   scores by quarter of knockdown strength
    test_mean_change.png   predicted against observed mean change over 2,000 genes, four knockdowns
    test_cells.png         control, observed and predicted cells for the four strongest knockdowns
Validation figure (how the final model was chosen; skipped if those runs are not on disk):
    val_training_length.png  energy distance against training steps, large and small networks

Inputs: <run>/eval_test_<step>/ from evaluate.py, ridge on ESM2 from evaluate.py --baselines-only, and
CORUM at data/raw/corum/corum_human.txt for the partner split.

    python scripts/make_figures.py
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--run", default="runs/small_10k")
parser.add_argument("--step", default="7500")
parser.add_argument("--esm", default="runs/baselines/eval_test", help="evaluate.py --baselines-only output with ESM2")
parser.add_argument("--data-dir", default="data/processed/replogle_k562")
parser.add_argument("--corum", default="data/raw/corum/corum_human.txt")
parser.add_argument("--out", default="docs/figures")
args = parser.parse_args()

# Reference palette: three categorical slots (valid for every pair), gray for de-emphasis, text inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, LIGHT = "#9c9c9c", "#d4d4d4"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
METRICS = ["pearson_delta", "pearson_delta_de", "mse_de", "energy_distance"]
HIGHER_IS_BETTER = {"pearson_delta": True, "pearson_delta_de": True, "mse_de": False, "energy_distance": False}
NAMES = {"flow": "Flow (final model)", "ridge_string": "Ridge on STRING", "ridge_esm2": "Ridge on ESM2",
         "mean_shift": "Mean shift", "no_change": "No change"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "text.color": INK, "axes.titlesize": 10, "axes.titlecolor": INK, "axes.titlelocation": "left",
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "legend.frameon": False, "legend.fontsize": 9,
    "figure.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.15,
})
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)


def save(fig, name: str) -> None:
    fig.savefig(out / name)
    plt.close(fig)
    print(f"wrote {out / name}")


def header(fig, title: str, subtitle: str, handles=None) -> None:
    """Stack a legend, subtitle and title above the panels, left-aligned with the leftmost label."""
    fig.canvas.draw()
    renderer, inv = fig.canvas.get_renderer(), fig.transFigure.inverted()
    boxes = [ax.get_tightbbox(renderer).transformed(inv) for ax in fig.axes]
    x0, y = min(b.x0 for b in boxes), max(b.y1 for b in boxes)
    gap = 10 / 72 / fig.get_figheight()
    if handles:
        legend = fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(x0, y + gap), ncol=len(handles),
                            handlelength=1.6, borderaxespad=0, borderpad=0)
        fig.canvas.draw()
        y = legend.get_window_extent(renderer).transformed(inv).y1
    sub = fig.text(x0, y + gap, subtitle, fontsize=9, color=INK2, ha="left", va="bottom")
    fig.canvas.draw()
    y = sub.get_window_extent(renderer).transformed(inv).y1
    fig.text(x0, y + gap / 2, title, fontsize=12, fontweight="bold", color=INK, ha="left", va="bottom")


# ---- data ------------------------------------------------------------------------------------------
ev = Path(args.run) / f"eval_test_{args.step}"
table = pd.read_csv(ev / "per_pert.csv").replace({"method": {"ridge": "ridge_string"}})
esm = pd.read_csv(Path(args.esm) / "per_pert.csv")
esm = esm[esm.method == "ridge"].assign(method="ridge_esm2")
assert set(esm.pert) == set(table.pert), "ESM2 baseline scored different knockdowns"
table = pd.concat([table, esm], ignore_index=True)
effect = table.groupby("pert")["effect"].first()
strong = effect >= np.quantile(effect, 0.75)          # evaluate.py's strongest quarter
n_all, n_strong = len(effect), int(strong.sum())
wide = {m: table.pivot(index="pert", columns="method", values=m) for m in METRICS}
paired = pd.read_csv(ev / "paired.csv")

# ---- 1. absolute scores ----------------------------------------------------------------------------
order = ["flow", "ridge_string", "ridge_esm2", "mean_shift", "no_change"]
fig, axes = plt.subplots(2, 2, figsize=(8.6, 4.6), sharey=True, gridspec_kw={"hspace": 0.55, "wspace": 0.12})
for row, (subset, perts_in, n) in enumerate([("All test knockdowns", effect.index, n_all),
                                             ("Strongest quarter", effect.index[strong.to_numpy()], n_strong)]):
    for col, metric in enumerate(["pearson_delta", "energy_distance"]):
        ax = axes[row, col]
        values = wide[metric].loc[perts_in, order].mean()
        y = np.arange(len(order))
        ax.barh(y, values, height=0.56, color=[BLUE if m == "flow" else LIGHT for m in order])
        span = values.abs().max()
        for yi, v in zip(y, values):
            ax.text(v + 0.015 * span if v >= 0 else 0.015 * span, yi, f"{v:.3f}", va="center", fontsize=8.5,
                    color=INK if order[yi] == "flow" else INK2,
                    fontweight="bold" if order[yi] == "flow" else "normal")
        ax.set_xlim(min(0, values.min()) * 1.1, span * 1.18)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")
        better = "higher is better" if HIGHER_IS_BETTER[metric] else "lower is better"
        ax.set_title(f"{subset} ({n})\n{metric}, {better}", fontsize=9.5)
axes[0, 0].set_yticks(np.arange(len(order)), [NAMES[m] for m in order])
axes[0, 0].invert_yaxis()
header(fig, "The final model scores best on held-out knockdowns",
       "Test split, 366 knockdowns never seen in training, up to 200 cells each. Scored once.")
save(fig, "test_scores.png")

# ---- 2. paired differences from ridge on STRING ----------------------------------------------------
meta = json.loads((Path(args.data_dir) / "meta.json").read_text())
perts, split = np.array(meta["perts"]), np.array(meta["split"])
index = {g: i for i, g in enumerate(perts)}
partners = np.zeros((len(perts), len(perts)), dtype=bool)
for subunits in pd.read_csv(args.corum, sep="\t", usecols=["subunits_gene_name"])["subunits_gene_name"].dropna().str.split(";"):
    members = sorted({index[g] for g in subunits if g in index})
    partners[np.ix_(members, members)] = True
np.fill_diagonal(partners, False)
has_partner = pd.Series(partners[:, split == "train"].any(1), index=perts)

# Same bootstrap, seed and order as scripts/partner_split.py, so the intervals match its output.
rng = np.random.default_rng(0)


def interval(diff: np.ndarray) -> tuple[float, float, float]:
    boot = diff[rng.integers(0, len(diff), (10_000, len(diff)))].mean(1)
    return diff.mean(), *np.quantile(boot, [0.025, 0.975])


rows = {}  # (label, metric) -> (mean, lo, hi)
for metric in METRICS:
    d = (wide[metric]["flow"] - wide[metric]["ridge_string"])
    has = has_partner.reindex(d.index).to_numpy(bool)
    hybrid = np.where(has, d.to_numpy(), 0.0)
    rows[("partner", metric)] = interval(d.to_numpy()[has])
    rows[("no partner", metric)] = interval(d.to_numpy()[~has])
    rows[("hybrid", metric)] = interval(hybrid)
    for subset in ["all", "strongest_quarter"]:
        r = paired[(paired.subset == subset) & (paired.metric == metric) & (paired.method == "flow")].iloc[0]
        rows[(subset, metric)] = (r["diff"], r["lo"], r["hi"])
n_has = int(has_partner.reindex(effect.index).sum())
labels = [("all", f"All test knockdowns ({n_all})", BLUE), ("strongest_quarter", f"Strongest quarter ({n_strong})", BLUE),
          ("partner", f"CORUM partner in training ({n_has})", ORANGE),
          ("no partner", f"No partner in training ({n_all - n_has})", ORANGE),
          ("hybrid", f"Hybrid: flow with a partner,\nridge without ({n_all})", ORANGE)]
ypos = [0, 1, 2.6, 3.6, 4.6]
fig, axes = plt.subplots(1, 4, figsize=(10, 3.6), sharey=True, gridspec_kw={"wspace": 0.18})
for ax, metric in zip(axes, METRICS):
    for y, (key, _, color) in zip(ypos, labels):
        mean, lo, hi = rows[(key, metric)]
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.plot(mean, y, "o", ms=7, color=color, mec="white", mew=1.5)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(metric, fontsize=9.5)
    ax.set_xlabel("flow better →" if HIGHER_IS_BETTER[metric] else "← flow better")
    lo_all = min(rows[(k, metric)][1] for k, _, _ in labels)
    hi_all = max(rows[(k, metric)][2] for k, _, _ in labels)
    pad = 0.12 * (hi_all - lo_all)
    ax.set_xlim(min(lo_all, 0) - pad, max(hi_all, 0) + pad)
axes[0].set_yticks(ypos, [text for _, text, _ in labels])
axes[0].invert_yaxis()
handles = [plt.Line2D([], [], color=BLUE, marker="o", lw=2, mec="white", label="Headline, planned before scoring"),
           plt.Line2D([], [], color=ORANGE, marker="o", lw=2, mec="white", label="Secondary: a rule found on validation")]
header(fig, "Flow minus ridge on STRING, per knockdown, with 95% bootstrap intervals",
       "Test split. Intervals that do not cross zero are differences beyond the noise.", handles)
save(fig, "test_vs_ridge.png")

# ---- 3. by knockdown strength ----------------------------------------------------------------------
quarter = pd.qcut(effect, 4, labels=["Weakest", "Second", "Third", "Strongest"])
series = [("flow", BLUE), ("ridge_string", ORANGE), ("ridge_esm2", AQUA)]
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"wspace": 0.28})
x = np.arange(4)
pd_q = wide["pearson_delta"].groupby(quarter, observed=True).mean()
ed_q = wide["energy_distance"].groupby(quarter, observed=True).mean()
for method, color in series:
    left.plot(x, pd_q[method], color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=NAMES[method])
    right.plot(x, ed_q[method] / ed_q["no_change"], color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5)
right.axhline(1, color=GRAY, lw=1)
right.text(3.55, 1.02, "no change", color=INK2, ha="right", va="bottom", fontsize=8.5)
for ax in (left, right):
    ax.set_xticks(x, [f"{q}\nquarter" for q in pd_q.index])
    ax.grid(axis="y")
    ax.set_xlim(-0.3, 3.6)
    ax.set_xlabel("knockdown strength (about 92 knockdowns each)")
left.set_ylim(0, None)
left.set_title("pearson_delta, higher is better", fontsize=9.5)
right.set_title("energy_distance ÷ no change's, lower is better", fontsize=9.5)
header(fig, "Strong knockdowns are predictable; the weakest barely move the cells",
       "Test split. Above the gray line, predicting no change at all is closer to the observed cells.",
       left.get_legend_handles_labels()[0])
save(fig, "test_by_strength.png")

# ---- 4. predicted against observed mean change ----------------------------------------------------
deltas = np.load(ev / "deltas.npz")
row_of = {p: i for i, p in enumerate(deltas["perts"])}
ranked = effect.sort_values(ascending=False)
picks = [(0, "strongest"), (round(0.25 * (len(ranked) - 1)), "75th percentile"),
         (round(0.5 * (len(ranked) - 1)), "median"), (round(0.75 * (len(ranked) - 1)), "25th percentile")]
fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.0), gridspec_kw={"wspace": 0.32})
for ax, (rank, name) in zip(axes, picks):
    pert = ranked.index[rank]
    true, pred = deltas["true"][row_of[pert]], deltas["pred_flow"][row_of[pert]]
    lim = 1.08 * max(np.abs(true).max(), np.abs(pred).max())
    ax.plot([-lim, lim], [-lim, lim], color=AXIS, lw=0.8)
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    ax.scatter(true, pred, s=5, color=BLUE, alpha=0.45, linewidths=0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    r_flow, r_ridge = wide["pearson_delta"].loc[pert, ["flow", "ridge_string"]]
    ax.set_title(f"{pert}, {name} effect", fontsize=9.5)
    ax.text(0.03, 0.97, f"r = {r_flow:.2f} (ridge {r_ridge:.2f})", transform=ax.transAxes, va="top",
            fontsize=8.5, color=INK2)
    ax.set_xlabel("observed change")
axes[0].set_ylabel("predicted change (flow)")
header(fig, "Predicted against observed mean expression change, 2,000 genes per knockdown",
       "Test knockdowns at four strengths. Points on the diagonal are predicted exactly.")
save(fig, "test_mean_change.png")

# ---- 5. cells --------------------------------------------------------------------------------------
cells = np.load(ev / "cells.npz")
kept = sorted({k.split("|")[0] for k in cells.files}, key=lambda p: -effect[p])[:4]
fig, axes = plt.subplots(2, 4, figsize=(10.4, 5.4), gridspec_kw={"hspace": 0.3, "wspace": 0.12})
for col, pert in enumerate(kept):
    control, true = cells[f"{pert}|control"], cells[f"{pert}|true"]
    # Axes from the real cells only: PCA of this knockdown's control and observed cells.
    both = np.vstack([control, true])
    mean = both.mean(0)
    basis = np.linalg.svd(both - mean, full_matrices=False)[2][:2]
    proj = lambda c: (c - mean) @ basis.T  # noqa: E731
    for row, method in enumerate(["ridge", "flow"]):
        ax = axes[row, col]
        for points, color, size in [(control, LIGHT, 7), (true, BLUE, 9), (cells[f"{pert}|{method}"], ORANGE, 9)]:
            p = proj(points)
            ax.scatter(p[:, 0], p[:, 1], s=size, color=color, alpha=0.75, edgecolors="white", linewidths=0.3)
        ed = wide["energy_distance"].loc[pert, "flow" if method == "flow" else "ridge_string"]
        ax.set_xlabel(f"energy distance {ed:.2f}")
        ax.set_xticks([])
        ax.set_yticks([])
        if row == 0:
            ax.set_title(pert, fontsize=10)
        if col == 0:
            ax.set_ylabel("Ridge on STRING" if method == "ridge" else "Flow (final model)", fontsize=9.5, color=INK)
handles = [plt.Line2D([], [], ls="", marker="o", ms=7, color=c, label=t) for c, t in
           [(LIGHT, "Control cells (the input)"), (BLUE, "Observed knocked-down cells"), (ORANGE, "Predicted cells")]]
header(fig, "Cells predicted from control cells, the four strongest test knockdowns",
       "Axes: the first two principal components of each knockdown's control and observed cells.", handles)
save(fig, "test_cells.png")

# ---- 6. validation: training length ----------------------------------------------------------------
val_runs = {"latent1_string_30k": ("Large network (width 256, depth 6)", BLUE),
            "overfit_small": ("Small network (width 128, depth 3)", ORANGE),
            "small_10k": ("Small network, 10k-step schedule (final)", AQUA)}
if all((Path("runs") / r).is_dir() for r in val_runs):
    def scored(run: str, split: str) -> dict[int, Path]:
        dirs = Path("runs", run).glob(f"eval_{split}_*")
        return {int(d.name.rsplit("_", 1)[1]): d for d in dirs if d.name.rsplit("_", 1)[1].isdigit()}

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.4, 3.6), gridspec_kw={"wspace": 0.25})
    for split, color, label in [("train", GRAY, "training knockdowns"), ("val", BLUE, "validation knockdowns")]:
        steps = sorted(scored("latent1_string_30k", split))
        ed = [pd.read_csv(scored("latent1_string_30k", split)[s] / "summary.csv")
              .query("subset == 'all' and method == 'flow'")["energy_distance"].iloc[0] for s in steps]
        left.plot(np.array(steps) / 1000, ed, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5)
        left.text(steps[-1] / 1000 + 0.8, ed[-1], label, color=INK2, va="center", fontsize=8.5)
    left.set_title("Large network: energy distance, lower is better", fontsize=9.5)
    left.set_xlim(0, 42)
    left.set_xticks([0, 10, 20, 30])
    for offset, (run, (label, color)) in zip([-0.35, 0.0, 0.35], val_runs.items()):  # keep intervals apart
        found = scored(run, "val")
        steps = sorted(found)
        r = [pd.read_csv(found[s] / "paired.csv").query(
            "subset == 'all' and metric == 'energy_distance' and method == 'flow'").iloc[0] for s in steps]
        mean = np.array([x["diff"] for x in r])
        err = np.array([[x["diff"] - x["lo"] for x in r], [x["hi"] - x["diff"] for x in r]])
        k = np.array(steps) / 1000 + offset
        right.errorbar(k, mean, yerr=err, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5,
                       elinewidth=1, capsize=0, label=label)
    right.axhline(0, color=GRAY, lw=1)
    right.text(33.5, 0.003, "ridge", color=INK2, ha="right", va="bottom", fontsize=8.5)
    final = pd.read_csv(scored("small_10k", "val")[7500] / "paired.csv").query(
        "subset == 'all' and metric == 'energy_distance' and method == 'flow'").iloc[0]["diff"]
    right.annotate("final model,\nstep 7,500", (7.5, final), (12, final - 0.045), fontsize=8.5, color=INK2,
                   arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    right.set_title("Flow minus ridge on STRING, validation (95% intervals)", fontsize=9.5)
    right.set_xlim(0, 34)
    right.set_xticks([0, 10, 20, 30])
    for ax in (left, right):
        ax.grid(axis="y")
        ax.set_xlabel("training steps (thousands)")
    header(fig, "Longer training memorises the training knockdowns; a smaller network holds up",
           "Validation split only: this is how the final model was chosen, before test was scored.",
           right.get_legend_handles_labels()[0])
    save(fig, "val_training_length.png")
else:
    print("skipped val_training_length.png: needs runs/" + ", runs/".join(val_runs))

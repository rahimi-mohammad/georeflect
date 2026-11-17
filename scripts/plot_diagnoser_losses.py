from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from georeflect.data.locate import config_name, find_files  # noqa: E402

plt.rcParams.update({
    'text.usetex': True, 'font.family': 'serif', 'font.size': 14,
    'axes.labelsize': 16, 'axes.titlesize': 16, 'legend.fontsize': 13,
    'xtick.labelsize': 13, 'ytick.labelsize': 13,
})
FEATURE_LABELS = {"evidence": "evidence $r$", "confidence": "VGGT confidence", "evidence_and_confidence": "evidence + confidence"}


# New - 2026-11-10
def load_histories(roots, config: str, tuples: str) -> pd.DataFrame:
    files = find_files(roots, config, tuples, "fold_*", "history.csv")
    assert files, f"no '{config}/{tuples}/fold_*/history.csv' under {roots}"
    parts = []
    for f in files:
        with open(os.path.join(os.path.dirname(f), "train_summary.json")) as fh:
            best = json.load(fh)["best_epoch"]
        parts.append(pd.read_csv(f).assign(fold=os.path.basename(os.path.dirname(f)), best_epoch=best))
    return pd.concat(parts, ignore_index=True)


def median_curves(h: pd.DataFrame) -> pd.DataFrame:
    # median over the folds still training; stop once fewer than half of them remain
    n = h.fold.nunique()
    g = h.groupby("epoch")
    q = pd.DataFrame({"folds": g.size(), "train_p50": g.train_loss.median(), "train_p25": g.train_loss.quantile(0.25),
                      "train_p75": g.train_loss.quantile(0.75), "val_p50": g.val_loss.median(),
                      "val_p25": g.val_loss.quantile(0.25), "val_p75": g.val_loss.quantile(0.75)})
    return q[q.folds >= math.ceil(n / 2)]


def panel_title(c: dict) -> str:
    # New - 2026-11-10: MLP on the evidence summary, or CNN on images, geometry and evidence maps
    if "pair_maps" in c:
        return f"$I$ + $G$ + $r$, CNN {'-'.join(map(str, c['model_params']['channels']))}"
    return f"{FEATURE_LABELS[c['features']]}, MLP {'-'.join(map(str, c['model_params']['hidden']))}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", required=True, help="diagnoser configs, one panel each, in this order")
    p.add_argument("--tuples", required=True)
    p.add_argument("--run-roots", nargs="+", required=True, help="searched recursively for <config>/<tuples>/fold_*/history.csv")
    p.add_argument("--ncols", type=int, default=3)
    p.add_argument("--out", required=True, help="PDF path; a CSV with the plotted medians is written next to it")
    a = p.parse_args()
    tuples = config_name(a.tuples)
    panels = []
    for path in a.configs:
        with open(path) as f:
            c = json.load(f)
        h = load_histories(a.run_roots, config_name(path), tuples)
        q = median_curves(h).assign(best_epoch_median=h.groupby("fold").best_epoch.first().median())
        panels.append((panel_title(c), q, h.fold.nunique()))
    ncols = min(a.ncols, len(panels))
    nrows = math.ceil(len(panels) / ncols)
    x_max = max(q.index.max() for _, q, _ in panels)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows), sharey=True, squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        if k >= len(panels):
            ax.set_visible(False)
            continue
        title, q, n_folds = panels[k]
        ep = q.index.to_numpy()
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.set_xlim(-0.3 * x_max, 1.3 * x_max)
        ax.fill_between(ep, q.train_p25, q.train_p75, color='tab:blue', alpha=0.2, linewidth=0)
        ax.fill_between(ep, q.val_p25, q.val_p75, color='tab:orange', alpha=0.2, linewidth=0)
        ax.plot(ep, q.train_p50, color='tab:blue', linestyle='-', linewidth=2.5, label='train loss, median over rounds')
        ax.plot(ep, q.val_p50, color='tab:orange', linestyle='--', linewidth=2.5, label='validation loss, median over rounds')
        ax.axvline(q.best_epoch_median.iloc[0], color='black', linestyle=':', linewidth=2.5, label='kept epoch, median')
        ax.set_title(f"{title} ({n_folds} rounds)", fontsize=13)
        if k // ncols == nrows - 1:
            ax.set_xlabel('epoch')
        if k % ncols == 0:
            ax.set_ylabel('class-weighted cross-entropy')
    handles, labels = [], []
    for ax in axes.ravel():
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
    plt.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, bbox_inches='tight')
    pd.concat([q.assign(panel=t) for t, q, _ in panels]).reset_index().to_csv(os.path.splitext(a.out)[0] + '.csv', index=False)
    print(a.out, flush=True)


if __name__ == "__main__":
    main()

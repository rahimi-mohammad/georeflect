from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from georeflect.backbones.store import load_group  # noqa: E402
from georeflect.data.locate import config_name, find_files, scene_paths  # noqa: E402
from georeflect.data.scene import PreparedScene  # noqa: E402
from georeflect.data.tuples import TuplesConfig  # noqa: E402
from georeflect.diagnosis_analysis import KEYS, SIX_WAY_CLASSES, load_joined  # noqa: E402
from georeflect.estimates import InitialEstimate  # noqa: E402
from georeflect.reference_errors import ErrorConfig, depth_scale, reference_tracks  # noqa: E402
from georeflect.runmeta import run_metadata  # noqa: E402

STYLE = {'font.family': 'serif', 'font.size': 14, 'axes.labelsize': 16, 'axes.titlesize': 16, 'legend.fontsize': 13,
         'xtick.labelsize': 13, 'ytick.labelsize': 13, 'mathtext.fontset': 'cm'}
PROBS = [f"p_{c}" for c in SIX_WAY_CLASSES]


# New - 2026-11-18
@dataclass(frozen=True)
class SamplesReportConfig:
    backbone: str
    errors: str
    evidence: str
    datasets: Dict[str, Dict[str, str]]
    samples_per_dataset: int
    seed: int
    matches_drawn: int
    depth_error_max: float

    @classmethod
    def from_json(cls, path: str) -> "SamplesReportConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        for name, spec in d["datasets"].items():
            assert set(spec) == {"tuples", "diagnoser"}, f"dataset '{name}' needs exactly 'tuples' and 'diagnoser'"
        return cls(**d)


# New - 2026-11-18
def set_style() -> None:
    usetex = shutil.which("latex") is not None
    if not usetex:
        print("warning: no latex here; figures use mathtext with Computer Modern. For text.usetex, install "
              "texlive-latex-extra, cm-super and dvipng on the machine", flush=True)
    plt.rcParams.update({**STYLE, "text.usetex": usetex})


def tex(s: str) -> str:
    return s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


# New - 2026-11-18: held-out predictions of one diagnoser config; every pair is predicted by the round that held its scene out
def held_out_predictions(roots: List[str], diagnoser: str, tuples: str) -> pd.DataFrame:
    files = find_files(roots, "diagnoser_eval", diagnoser, tuples, "test", "predictions.csv")
    assert len(files) == 1, f"expected one 'diagnoser_eval/{diagnoser}/{tuples}/test/predictions.csv' under {roots}, got {files}"
    pred = pd.read_csv(files[0], dtype={"scene": str, "tuple_name": str, "dataset": str})
    assert not pred.duplicated(KEYS).any(), f"duplicate pairs in {files[0]}"
    return pred[KEYS + ["fold", "label", "prediction"] + PROBS]


def backbone_record(roots: List[str], backbone: str, tuples: str, scene: str, n: int, name: str) -> Dict[str, np.ndarray]:
    files = [f for f in find_files(roots, backbone, tuples, f"{scene}__n{n}__shard_*.npz") if not f.endswith(".partial.npz")]
    for f in files:
        records, _ = load_group(f)
        if name in records:
            return records[name]
    raise FileNotFoundError(f"tuple {name} in none of {files}; add the backbone outputs of its shard to the roots")


# New - 2026-11-18: centres and optical axes of all views in the frame of view 1; translations scaled by s
def cameras_in_first_view(T: np.ndarray, s: float) -> Tuple[np.ndarray, np.ndarray]:
    assert T.ndim == 3 and T.shape[1:] == (4, 4)
    R0, t0 = T[0, :3, :3], T[0, :3, 3]
    R = T[:, :3, :3] @ R0.T
    t = (T[:, :3, 3] - np.einsum("nij,j->ni", R, t0)) * s
    centres = -np.einsum("nji,nj->ni", R, t)
    axes = np.einsum("nji,j->ni", R, np.array([0.0, 0.0, 1.0]))
    return centres, axes


def views_figure(images: np.ndarray, ref: np.ndarray, pred: np.ndarray, abs_rel: List[float], err_max: float,
                 path: str) -> None:
    n, H, W = ref.shape
    valid = ref > 0
    lo, hi = np.percentile(ref[valid], [2, 98])
    rel = np.where(valid, np.abs(pred - ref) / np.where(valid, ref, 1.0), np.nan)
    depth_cmap, err_cmap = plt.get_cmap("turbo").copy(), plt.get_cmap("magma").copy()
    depth_cmap.set_bad("black")
    err_cmap.set_bad("0.75")
    fig, axes = plt.subplots(4, n, figsize=(2.9 * n + 2.4, 4 * 2.9 * H / W + 0.8), squeeze=False, layout="constrained")
    for k in range(n):
        axes[0, k].imshow(images[k])
        axes[0, k].set_title(rf"$I_{{{k + 1}}}$")
        im_d = axes[1, k].imshow(np.ma.masked_where(~valid[k], ref[k]), cmap=depth_cmap, vmin=lo, vmax=hi)
        axes[2, k].imshow(pred[k], cmap=depth_cmap, vmin=lo, vmax=hi)
        im_e = axes[3, k].imshow(np.ma.masked_invalid(rel[k]), cmap=err_cmap, vmin=0, vmax=err_max)
        axes[3, k].set_title(rf"$\mathrm{{AbsRel}}={100 * abs_rel[k]:.1f}\%$", fontsize=13)
    for r, label in enumerate([r"image", r"$D^{\ast}$ reference", r"$s\,D$ VGGT", r"rel.\ error"]):
        axes[r, 0].set_ylabel(label)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im_d, ax=axes[1:3, :].ravel().tolist(), label=r"depth (m)", shrink=0.9)
    fig.colorbar(im_e, ax=axes[3, :].ravel().tolist(), label=r"$|sD-D^{\ast}|/D^{\ast}$", shrink=0.9)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def geometry_figure(est: InitialEstimate, ref_T: np.ndarray, s: float, images: np.ndarray, pair: Tuple[int, int],
                    pair_row: pd.Series, uv_ref: np.ndarray, visible: np.ndarray, ecfg: ErrorConfig, drawn: int,
                    rng: np.random.Generator, path: str) -> None:
    fig = plt.figure(figsize=(17, 5.6), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.3])
    ax = fig.add_subplot(gs[0])
    handles = []
    for (T, scale, color, name) in [(ref_T, 1.0, "C0", "reference"), (est.T, s, "C1", r"VGGT, $\times s$")]:
        c, a = cameras_in_first_view(T, scale)
        span = max(np.ptp(c[:, 0]), np.ptp(c[:, 2]), 1e-3)
        handles.append(ax.plot(c[:, 0], c[:, 2], "o", color=color, markersize=7, label=name)[0])
        ax.quiver(c[:, 0], c[:, 2], a[:, 0], a[:, 2], color=color, angles="xy", scale_units="xy",
                  scale=1.0 / (0.25 * span), width=0.006)
        if color == "C0":
            for k in range(len(c)):
                ax.annotate(rf"${k + 1}$", (c[k, 0], c[k, 2]), textcoords="offset points", xytext=(6, 6), fontsize=13)
    ax.set_xlabel(r"$x$ (m), view 1 frame")
    ax.set_ylabel(r"$z$ (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.3)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_title(r"camera centres and viewing directions")

    i, j = pair
    ax = fig.add_subplot(gs[1])
    gap = 12
    H, W = images.shape[1:3]
    canvas = np.full((H, 2 * W + gap, 3), 255, np.uint8)
    canvas[:, :W], canvas[:, W + gap:] = images[i], images[j]
    ax.imshow(canvas)
    uv_i, uv_j, _, idx = est.pair_matches(i, j, ecfg.tau_vis)
    both = visible[idx, i] & visible[idx, j]
    epe = np.maximum(np.linalg.norm(uv_i - uv_ref[idx, i], axis=-1), np.linalg.norm(uv_j - uv_ref[idx, j], axis=-1))
    kind = np.where(~both, 2, np.where(epe > ecfg.match_outlier_px, 1, 0))
    show = rng.choice(len(idx), size=min(drawn, len(idx)), replace=False) if len(idx) else np.array([], int)
    styles = [("C2", rf"error $\leq {ecfg.match_outlier_px:g}$ px"), ("C3", rf"error $> {ecfg.match_outlier_px:g}$ px"),
              ("0.55", r"not visible in the reference")]
    for c, (color, label) in enumerate(styles):
        m = show[kind[show] == c]
        ax.plot([uv_i[m, 0], uv_j[m, 0] + W + gap], [uv_i[m, 1], uv_j[m, 1]], "-", color=color, linewidth=1.0, alpha=0.85)
        handles.append(ax.plot([], [], "-", color=color, linewidth=2.5, label=label)[0])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(rf"matches $M_{{{i + 1},{j + 1}}}$: {len(idx)} tracks, {len(show)} drawn; "
                 rf"${100 * pair_row.match_outlier_frac:.1f}\%$ off by $>{ecfg.match_outlier_px:g}$ px")
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=5,
               frameon=False)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fmt(x: float, digits: int, bold: bool = False) -> str:
    if not np.isfinite(x):
        return "--"
    s = f"{x:.{digits}f}"
    return rf"\textbf{{{s}}}" if bold else s


# New - 2026-11-18: one row per view pair: errors and label, the evidence a diagnoser sees, its held-out prediction
def pair_table(g: pd.DataFrame, th: dict) -> Tuple[pd.DataFrame, str]:
    cls = lambda v: SIX_WAY_CLASSES[int(v)] if np.isfinite(v) and int(v) >= 0 else "unlabelled"  # noqa: E731
    t = pd.DataFrame({
        "view_i": g.view_i + 1, "view_j": g.view_j + 1,
        "depth_abs_rel_i": g.depth_abs_rel_i, "depth_abs_rel_j": g.depth_abs_rel_j,
        "rotation_error_deg": g.rotation_error_deg, "translation_direction_error_deg": g.translation_direction_error_deg,
        "match_outlier_frac": g.match_outlier_frac, "label": g.label.map(cls),
        "reproj_median_px": g.reproj_median_px, "epi_sampson_median_px": g.epi_sampson_median_px,
        "pose_rotation_gap_deg": g.pose_rotation_gap_deg, "pose_direction_gap_deg": g.pose_direction_gap_deg,
        "pnp_rotation_gap_deg_max": np.fmax(g.pnp_rotation_gap_deg_ij, g.pnp_rotation_gap_deg_ji),
        "dense_consistent_frac_min": np.fmin(g.dense_consistent_frac_ij, g.dense_consistent_frac_ji),
        "photo_ncc_median_min": np.fmin(g.photo_ncc_median_ij, g.photo_ncc_median_ji),
        "prediction": g.prediction.map(cls),
        "prediction_prob": [r[f"p_{SIX_WAY_CLASSES[int(r.prediction)]}"] if np.isfinite(r.prediction) else np.nan
                            for _, r in g.iterrows()]})
    lines = [r"\begin{tabular}{l rrrr l | rrrrrrr | l}", r"\toprule",
             r"& \multicolumn{5}{c|}{errors against the reference, then the label} & "
             r"\multicolumn{7}{c|}{evidence $r$ (no reference used)} & diagnoser \\",
             r"pair & depth $i$/$j$ \% & rot.\ $^\circ$ & dir.\ $^\circ$ & match \% & label & reproj px & epi px & "
             r"pose rot.\ $^\circ$ & pose dir.\ $^\circ$ & PnP rot.\ $^\circ$ & dense cons. & photo NCC & prediction ($p$) \\",
             r"\midrule"]
    for _, r in t.iterrows():
        pred = "--" if r.prediction == "unlabelled" else f"{r.prediction} ({r.prediction_prob:.2f})"
        if r.prediction != r.label and r.label != "unlabelled":
            pred = rf"\textcolor{{red}}{{{pred}}}"
        lines.append(" & ".join([
            f"{r.view_i}--{r.view_j}",
            f"{fmt(100 * r.depth_abs_rel_i, 1, r.depth_abs_rel_i > th['depth_abs_rel'])} / "
            f"{fmt(100 * r.depth_abs_rel_j, 1, r.depth_abs_rel_j > th['depth_abs_rel'])}",
            fmt(r.rotation_error_deg, 2, r.rotation_error_deg > th["rotation_deg"]),
            fmt(r.translation_direction_error_deg, 2, r.translation_direction_error_deg > th["translation_direction_deg"]),
            fmt(100 * r.match_outlier_frac, 1, r.match_outlier_frac > th["match_outlier_frac"]),
            r.label, fmt(r.reproj_median_px, 2), fmt(r.epi_sampson_median_px, 3), fmt(r.pose_rotation_gap_deg, 2),
            fmt(r.pose_direction_gap_deg, 2), fmt(r.pnp_rotation_gap_deg_max, 2), fmt(r.dense_consistent_frac_min, 2),
            fmt(r.photo_ncc_median_min, 2), pred]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return t, "\n".join(lines) + "\n"


def sample_tex(k: int, row: dict, frames: List[str], folder: str) -> str:
    names = ", ".join(rf"$I_{{{v + 1}}}$ = \texttt{{{tex(f)}}}" for v, f in enumerate(frames))
    return "\n".join([
        r"\clearpage",
        rf"\section*{{Sample {k + 1}: {row['dataset']}, scene \texttt{{{tex(row['scene'])}}}, $N={row['n_views']}$}}",
        rf"\addcontentsline{{toc}}{{section}}{{Sample {k + 1}: {row['dataset']}, $N={row['n_views']}$}}",
        rf"Tuple \texttt{{{tex(row['tuple_name'])}}}. Frames: {names}. "
        rf"Depth scale $s={row['depth_scale']:.3g}$. Diagnoser round {row['fold']}, which held this scene out. "
        rf"Diagnoser correct on {row['pairs_correct']} of {row['pairs_labelled']} labelled pairs.",
        r"\begin{center}",
        rf"\includegraphics[width=\linewidth,height=0.62\textheight,keepaspectratio]{{\samplesdir/{folder}/views.pdf}}",
        r"\end{center}",
        r"\begin{center}",
        rf"\includegraphics[width=\linewidth,height=0.42\textheight,keepaspectratio]{{\samplesdir/{folder}/geometry.pdf}}",
        r"\end{center}",
        r"\begin{center}\scriptsize",
        rf"\input{{\samplesdir/{folder}/pairs_table.tex}}",
        r"\end{center}", ""])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--roots", nargs="+", required=True, help="searched recursively for scenes, backbone outputs, tables, predictions")
    p.add_argument("--out-root", required=True)
    a = p.parse_args()
    cfg = SamplesReportConfig.from_json(a.config)
    ecfg = ErrorConfig.from_json(cfg.errors)
    assert ecfg.backbone == cfg.backbone, (ecfg.backbone, cfg.backbone)
    set_style()
    print(json.dumps(asdict(cfg)), flush=True)
    rng = np.random.default_rng(cfg.seed)
    out = os.path.join(a.out_root, config_name(a.config))
    os.makedirs(out, exist_ok=True)
    rows, k = [], 0
    for dataset, spec in cfg.datasets.items():
        tcfg, tuples = TuplesConfig.from_json(spec["tuples"]), config_name(spec["tuples"])
        with open(spec["diagnoser"]) as f:
            dcfg = json.load(f)
        assert dcfg["errors"] == config_name(cfg.errors) and dcfg["evidence"] == cfg.evidence, \
            f"{spec['diagnoser']} was trained on other errors or evidence tables"
        assert dcfg["thresholds"]["kind"] == "absolute", "the table marks errors over fixed thresholds"
        # 1. errors, evidence and held-out predictions of every pair
        pairs = load_joined(a.roots, a.roots, config_name(cfg.errors), cfg.evidence, [tuples])
        pairs = pairs[pairs.dataset == dataset]
        pred = held_out_predictions(a.roots, config_name(spec["diagnoser"]), tuples)
        pairs = pairs.merge(pred, on=KEYS, how="left", validate="one_to_one")
        # 2. tuples drawn uniformly among those the diagnoser predicted
        names = np.array(sorted(pairs.tuple_name[pairs.prediction.notna()].unique()))
        assert len(names) >= cfg.samples_per_dataset, f"{dataset}: only {len(names)} predicted tuples"
        picks = rng.choice(names, size=cfg.samples_per_dataset, replace=False)
        paths = scene_paths(a.roots, tcfg.prepared)
        for name in picks:
            # 3. G^(0) = (D, T, M) from the backbone, the reference, and the per-pair rows
            g = pairs[pairs.tuple_name == name].sort_values(["view_i", "view_j"]).reset_index(drop=True)
            scene, n = g.scene.iloc[0], int(g.n_views.iloc[0])
            est = InitialEstimate.from_record(name, backbone_record(a.roots, cfg.backbone, tuples, scene, n, name))
            sc = PreparedScene.load(paths[scene])
            idx = est.frame_indices
            ref_D, ref_T = sc.gt_depth[idx], sc.gt_T[idx].astype(np.float64)
            s = depth_scale(est.depth, ref_D)
            abs_rel = [float(g.depth_abs_rel_i[g.view_i == v].iloc[0]) if (g.view_i == v).any()
                       else float(g.depth_abs_rel_j[g.view_j == v].iloc[0]) for v in range(n)]
            folder = f"sample_{k + 1:02d}__{name}"
            os.makedirs(os.path.join(out, folder), exist_ok=True)
            views_figure(sc.images[idx], ref_D, s * est.depth, abs_rel, cfg.depth_error_max,
                         os.path.join(out, folder, "views.pdf"))
            uv_ref, visible, _ = reference_tracks(est, ref_D, ref_T, est.K, ecfg.ref_depth_rel_tol)
            worst = int(g.match_outlier_frac.fillna(-1.0).idxmax())
            pair = (int(g.view_i[worst]), int(g.view_j[worst]))
            geometry_figure(est, ref_T, s, sc.images[idx], pair, g.loc[worst], uv_ref, visible, ecfg, cfg.matches_drawn,
                            rng, os.path.join(out, folder, "geometry.pdf"))
            # 4. the pair table: errors -> label, evidence -> prediction
            table, table_tex = pair_table(g, dcfg["thresholds"])
            table.to_csv(os.path.join(out, folder, "pairs.csv"), index=False)
            with open(os.path.join(out, folder, "pairs_table.tex"), "w") as f:
                f.write(table_tex)
            lab = table.label != "unlabelled"
            row = {"sample": k + 1, "dataset": dataset, "scene": scene, "tuple_name": name, "n_views": n,
                   "frames": " ".join(sc.frame_names[i] for i in idx), "fold": int(g.fold.dropna().iloc[0]),
                   "depth_scale": s, "pairs": len(g), "pairs_labelled": int(lab.sum()),
                   "pairs_correct": int((table.prediction == table.label)[lab].sum()), "matches_pair": f"{pair[0] + 1}-{pair[1] + 1}",
                   "labels": " ".join(f"{c}:{int((table.label == c).sum())}" for c in SIX_WAY_CLASSES if (table.label == c).any())}
            with open(os.path.join(out, folder, "sample.tex"), "w") as f:
                f.write(sample_tex(k, row, [sc.frame_names[i] for i in idx], folder))
            rows.append(row)
            print(f"sample {k + 1}: {dataset} {name}, {len(g)} pairs, diagnoser {row['pairs_correct']}/{row['pairs_labelled']}",
                  flush=True)
            k += 1
    samples = pd.DataFrame(rows)
    samples.to_csv(os.path.join(out, "samples.csv"), index=False)
    with open(os.path.join(out, "samples.tex"), "w") as f:
        f.write("".join(rf"\input{{\samplesdir/sample_{r['sample']:02d}__{r['tuple_name']}/sample.tex}}" + "\n" for r in rows))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(run_metadata(a.config, asdict(cfg), seed=cfg.seed), f, indent=1)
    print(samples.drop(columns=["frames"]).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

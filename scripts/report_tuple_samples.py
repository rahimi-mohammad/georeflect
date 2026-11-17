from __future__ import annotations

import argparse
import json
import math
import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import gridspec  # noqa: E402

from georeflect.data.overlap import pair_table  # noqa: E402,F401
from georeflect.data.scene import PreparedScene  # noqa: E402
from georeflect.data.tuples import TuplesConfig, overlap_matrix  # noqa: E402

plt.rcParams.update({
    'text.usetex': True, 'font.family': 'serif', 'font.size': 14,
    'axes.labelsize': 16, 'axes.titlesize': 16, 'legend.fontsize': 13,
    'xtick.labelsize': 13, 'ytick.labelsize': 13,
})


# New - 2026-11-09
def tex(s: str) -> str:
    return s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def bin_low(b: str) -> float:
    return float(b.split("_to_")[0])


def pick_samples(manifest: pd.DataFrame, rng: np.random.Generator) -> list:
    picks = []
    for (_, _), g in manifest.groupby(["scene", "n_views"], sort=True):
        bins = sorted(g.overlap_bin.unique(), key=bin_low)
        for b in dict.fromkeys([bins[0], bins[-1]]):
            cand = g[g.overlap_bin == b]
            picks.append(cand.iloc[int(rng.integers(len(cand)))])
    return picks


def tuple_figure(scene: PreparedScene, row: pd.Series, O: np.ndarray, path: str, max_cols: int) -> tuple:
    idx = [int(i) for i in row.frame_indices.split()]
    n = len(idx)
    cols, rows = min(n, max_cols), math.ceil(n / max_cols)
    dep = scene.gt_depth[idx]
    valid = dep > 0
    lo, hi = np.percentile(dep[valid], [2, 98])
    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("black")
    matrix_width = 1.25 if n <= max_cols else 2.0
    fig = plt.figure(figsize=(2.6 * cols + 2.6 * matrix_width, 3.6 * rows))
    gs = gridspec.GridSpec(2 * rows, cols + 1, figure=fig, width_ratios=[1] * cols + [matrix_width],
                           hspace=0.06, wspace=0.06)
    for k, i in enumerate(idx):
        r, c = divmod(k, cols)
        ax = fig.add_subplot(gs[2 * r, c])
        ax.imshow(scene.images[i])
        ax.text(0.02, 0.97, f"{k + 1}: {tex(scene.frame_names[i])}", transform=ax.transAxes, ha="left", va="top",
                fontsize=12, color="white", bbox=dict(facecolor="black", alpha=0.55, pad=1.5, edgecolor="none"))
        ax.set_axis_off()
        ax = fig.add_subplot(gs[2 * r + 1, c])
        ax.imshow(np.ma.masked_where(~valid[k], dep[k]), cmap=cmap, vmin=lo, vmax=hi)
        ax.set_axis_off()
    ax = fig.add_subplot(gs[:, cols])
    sub = O[np.ix_(idx, idx)].copy()
    np.fill_diagonal(sub, np.nan)
    blues = plt.get_cmap("Blues").copy()
    blues.set_bad("0.85")
    ax.imshow(sub, vmin=0, vmax=1, cmap=blues)
    for a in range(n):
        for b in range(n):
            if a != b:
                ax.text(b, a, f"{sub[a, b]:.2f}", ha="center", va="center", fontsize=12 if n > 4 else 16,
                        color="white" if sub[a, b] > 0.6 else "black")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([str(k + 1) for k in range(n)])
    ax.set_yticklabels([str(k + 1) for k in range(n)])
    ax.yaxis.tick_right()
    ax.set_title("overlap $o_{ij}$", fontsize=14)
    ax.set_aspect("equal")
    fig.savefig(path, bbox_inches="tight", dpi=110)
    plt.close(fig)
    return float(lo), float(hi)


def counts_table(manifest: pd.DataFrame, bins: list) -> str:
    labels = [f"{a:g}_to_{b:g}" for a, b in zip(bins[:-1], bins[1:])]
    ns = sorted(manifest.n_views.unique())
    head = " & ".join([f"\\multicolumn{{{len(labels)}}}{{c}}{{$N={n}$}}" for n in ns])
    sub = " & ".join([f"${bin_low(l):g}$--${float(l.split('_to_')[1]):g}$" for l in labels] * len(ns))
    lines = ["\\setlength{\\tabcolsep}{3.5pt}", f"\\begin{{tabular}}{{l{'r' * len(labels) * len(ns)}}}", "\\toprule",
             f"Scene & {head} \\\\",
             f"$w(S)$ bin & {sub} \\\\", "\\midrule"]
    for scene, g in manifest.groupby("scene"):
        cells = [str(int(((g.n_views == n) & (g.overlap_bin == l)).sum())) for n in ns for l in labels]
        lines.append(f"{tex(scene)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def scenes_table(summary: pd.DataFrame) -> str:
    lines = ["\\begin{tabular}{lrrrr}", "\\toprule",
             "Scene & Frames & Valid depth & SfM points & SfM depth $|d/z-1|$, median \\\\", "\\midrule"]
    for r in summary.itertuples():
        lines.append(f"{tex(r.scene)} & {r.n_frames} & {100 * r.depth_valid_fraction:.0f}\\% & {r.n_sfm_points_checked} & "
                     f"{100 * r.sfm_depth_abs_rel_median:.2f}\\% \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="tuples config that produced the manifest")
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--max-cols", type=int, default=4)
    p.add_argument("--pdflatex", default="pdflatex")
    a = p.parse_args()
    cfg = TuplesConfig.from_json(a.config)
    name = os.path.splitext(os.path.basename(a.config))[0]
    prep = os.path.join(a.data_root, cfg.prepared)
    # New - 2026-11-12: scene ids such as 3864514494 must stay text
    manifest = pd.read_csv(os.path.join(prep, "tuples", f"{name}.csv"), dtype={"scene": str, "tuple_name": str})
    summary = pd.read_csv(os.path.join(prep, "scenes_summary.csv"), dtype={"scene": str})
    meta = json.load(open(os.path.join(prep, "tuples", f"{name}_meta.json")))
    out = os.path.join(a.out_root, name)
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    rng = np.random.default_rng(a.seed)

    # 1. sample figures: lowest and highest overlap bin for every scene and N
    scenes, blocks = {}, []
    picks = pick_samples(manifest, rng)
    for row in picks:
        if row.scene not in scenes:
            scenes[row.scene] = PreparedScene.load(os.path.join(prep, "scenes", f"{row.scene}.npz"))
            pairs = pd.read_csv(os.path.join(prep, cfg.overlap.dirname(), f"{row.scene}.csv"))
            scenes[row.scene + "/O"] = overlap_matrix(pairs, scenes[row.scene].n_frames)
        fig = os.path.join("figures", f"{row.tuple_name}.pdf")
        lo, hi = tuple_figure(scenes[row.scene], row, scenes[row.scene + "/O"], os.path.join(out, fig), a.max_cols)
        blocks.append(
            "\\begin{figure}[!htbp]\\centering\n"
            f"\\includegraphics[width=\\textwidth,height=0.42\\textheight,keepaspectratio]{{{fig}}}\n"
            f"\\caption{{\\texttt{{{tex(row.tuple_name)}}}: scene {tex(row.scene)}, $N={row.n_views}$, "
            f"weakest link $w(S)={row.weakest_link_overlap:.2f}$ (bin {tex(row.overlap_bin.replace('_to_', '--'))}), "
            f"mean pair overlap {row.mean_pair_overlap:.2f}, median triangulation angle "
            f"{row.median_pair_triangulation_angle_deg:.1f}$^\\circ$. Each image has its reference depth below it, "
            f"{lo:.1f}--{hi:.1f}\\,m (2nd--98th percentile, blue near, red far, black = no laser data).}}\n"
            "\\end{figure}\n")

    # 2. document
    sc = cfg.sampler_config
    body = TEMPLATE
    for k, v in {
        "@NAME@": tex(name), "@REV@": tex(meta["code_revision"]), "@DATE@": meta["date"][:10],
        "@SCENES@": ", ".join(tex(s) for s in summary.scene), "@NVIEWS@": ", ".join(map(str, cfg.n_views)),
        "@COUNT@": str(cfg.tuples_per_scene), "@MINOV@": f"{sc.min_overlap:g}",
        "@BINS@": ", ".join(f"{b:g}" for b in sc.overlap_bins), "@ATTEMPTS@": str(sc.attempts_per_tuple),
        "@STRIDE@": str(cfg.overlap.pixel_stride), "@TOL@": f"{cfg.overlap.depth_rel_tol:g}", "@SEED@": str(cfg.seed),
        "@COUNTS@": counts_table(manifest, sc.overlap_bins), "@SCENETABLE@": scenes_table(summary),
        "@KEXAMPLE@": k_example(next(s for k2, s in scenes.items() if not k2.endswith("/O"))),
        "@FIGURES@": "\n".join(blocks), "@EXAMPLE@": name_example(picks),
    }.items():
        body = body.replace(k, v)
    tex_path = os.path.join(out, "tuple_samples.tex")
    with open(tex_path, "w") as f:
        f.write(body)
    for _ in range(2):
        r = subprocess.run([a.pdflatex, "-interaction=nonstopmode", "-halt-on-error", "tuple_samples.tex"], cwd=out,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-3000:]
    print(os.path.join(out, "tuple_samples.pdf"))


def name_example(picks: list) -> str:
    row = max(picks, key=lambda r: (r.n_views <= 4, r.n_views))
    frames = row.frame_indices.split()
    return (f"\\texttt{{{tex(row.tuple_name)}}}: scene {tex(row.scene)}, $N={row.n_views}$ views, "
            f"frames {', '.join(frames[:-1])} and {frames[-1]}")


def k_example(scene: PreparedScene) -> str:
    K = scene.K[0]
    return (f"For {tex(scene.scene)}, frame {tex(scene.frame_names[0])}: $f_x'={K[0, 0]:.2f}$, $f_y'={K[1, 1]:.2f}$, "
            f"$c_x'={K[0, 2]:.2f}$, $c_y'={K[1, 2]:.2f}$ at $518\\times{scene.images.shape[1]}$.")


TEMPLATE = r"""\documentclass[10pt]{article}
\usepackage[margin=1.8cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx}
\usepackage[hidelinks]{hyperref}
\usepackage{placeins}
\setlength{\parskip}{4pt}\setlength{\parindent}{0pt}
\title{Stage 0, step 1: input tuples $I_{1:N}$}
\author{Config \texttt{@NAME@}\\ code @REV@, @DATE@}
\date{}
\begin{document}
\maketitle

\section*{What this shows}
A tuple $I_{1:N}$ is $N$ calibrated views of one static scene, with reference depth and poses, at VGGT's input size.
Each figure shows one tuple: the images, the reference depth of each view, and the pairwise overlap matrix.
For every scene and every $N$, two tuples are shown: one from the lowest and one from the highest overlap bin.
Scenes prepared so far: @SCENES@ (a local preview; the full run covers all 13 ETH3D training scenes).

\section*{How the views of a tuple are chosen}
\textbf{Tuple names.} \texttt{<scene>\_\_n<N>\_\_f\_<frame indices>}, e.g.\ @EXAMPLE@. A frame index is the photo's position in the scene's photo list sorted by file
name; each figure labels its images with the photo names.

\textbf{Notation.} For a view $i$ of a scene: $D_i(p)$ is the reference depth at pixel $p$, i.e.\ the distance along the
camera's viewing axis to the laser-scanned surface, in metres, with $D_i(p)=0$ where the laser has no data; $K_i$ is the
$3\times3$ intrinsic matrix; $T_i=(R_i,t_i)$ is the pose, so a world point $X$ has camera-$i$ coordinates $R_iX+t_i$.
A pixel $p=(u,v)$ has homogeneous form $\tilde p=(u,v,1)$, and $\pi(a,b,c)=(a/c,\,b/c)$.

\textbf{Directed overlap $o_{i\to j}$.} \emph{Of the surface that view $i$ sees, the fraction that view $j$ also sees.}
\begin{enumerate}\itemsep0pt
\item $P_i$: the pixels of view $i$ with $D_i(p)>0$, taking one pixel in every $@STRIDE@\times@STRIDE@$ block.
\item Lift each $p\in P_i$ to the surface point it shows, in world coordinates: $X_p=R_i^{\top}\bigl(D_i(p)\,K_i^{-1}\tilde p-t_i\bigr)$.
\item Look at it from view $j$: its depth in camera $j$ is $z_j(X_p)$, the third coordinate of $R_jX_p+t_j$, and the pixel
where it appears is $\pi_j(X_p)=\pi\bigl(K_j(R_jX_p+t_j)\bigr)$, rounded to the nearest pixel. $\Omega_j$ is the set of pixels of view $j$'s image.
\item $X_p$ counts as seen by view $j$ if it is in front of camera $j$ ($z_j>0$), lands inside the image
($\pi_j(X_p)\in\Omega_j$), view $j$ has reference depth there, and that depth agrees with the point's depth:
$\bigl|z_j(X_p)-D_j(\pi_j(X_p))\bigr|\le @TOL@\,D_j(\pi_j(X_p))$. The last test rejects points hidden behind a closer
surface in view $j$: there $D_j$ is much smaller than $z_j$.
\end{enumerate}
\[
o_{i\to j}=\frac{\#\{p\in P_i:\ X_p \text{ seen by view } j\}}{\#P_i}.
\]
\textbf{Overlap $o_{ij}$.} $o_{i\to j}$ is not symmetric. If view $j$ is a close-up of part of what view $i$ shows, most of
$j$ is inside $i$ ($o_{j\to i}$ high) but little of $i$ is inside $j$ ($o_{i\to j}$ low). We use the smaller direction,
\[
o_{ij}=o_{ji}=\min(o_{i\to j},\,o_{j\to i}),
\]
so a pair only counts as overlapping when each view shares a large part of what it sees with the other.

\textbf{The matrix in each figure.} Row $a$, column $b$ is $o_{ij}$ for the tuple's $a$-th and $b$-th views, numbered as in the
image labels (1 to $N$), not by frame index. It is symmetric because of the min. The diagonal would be $o_{ii}=1$ (a view
sees everything it sees) and is left blank.

\textbf{Growth sampler.} Start from a random view that has at least one partner with $o_{ij}\ge @MINOV@$. Repeatedly add a random view
that overlaps some current member by at least @MINOV@, until the tuple has $N$ views. This is repeated
$@ATTEMPTS@\times$ the target count, duplicates are dropped, and every view is therefore connected to the rest.
\textbf{Stratification.} Each candidate $S$ gets its weakest link
\[
w(S)=\min_{i\in S}\;\max_{j\in S,\,j\ne i}\,o_{ij},
\]
the overlap of the worst-connected view with its best partner. Candidates are binned at @BINS@ and drawn round-robin
over the bins until @COUNT@ tuples per scene and $N$ are chosen, or the candidates run out.
The random generator is seeded by (seed @SEED@, scene, $N$), so the same config always gives the same tuples.

\textbf{Choice of $N$.} $N$ is any integer $\ge2$ and at most the number of frames in the scene; this run uses
$N\in\{@NVIEWS@\}$. $N=2$ has no view triplets, so cycle evidence is unavailable there. Small scenes cannot supply
@COUNT@ distinct well-connected pairs, which is why some $N=2$ counts are below @COUNT@.

\begin{table}[h]\centering\small
@COUNTS@
\caption{Tuples per scene, $N$ and weakest-link bin.}
\end{table}

\section*{How the views are calibrated}
\textbf{Source.} ETH3D photographed each scene with a Nikon D3X ($6048\times4032$) and scanned it with a Faro Focus X 330
laser scanner. Its authors registered the images to the laser scans and publish, per scene, one camera with a
12-parameter THIN\_PRISM\_FISHEYE model $(f_x,f_y,c_x,c_y,k_1,k_2,p_1,p_2,k_3,k_4,s_{x1},s_{y1})$ and, per image, a
world-to-camera pose $T_i=(R_i,t_i)$ as a quaternion and translation. The reference depth maps are rendered from the
laser scan into the original fisheye images; they are z-depth (checked against ETH3D's SfM points).

\textbf{Lens model.} A camera-frame point projects through $(x,y)=(X/Z,Y/Z)$, $r=\sqrt{x^2+y^2}$, $\theta=\arctan r$,
$(u_d,v_d)=\tfrac{\theta}{r}(x,y)$, $t_r=1+k_1\theta^2+k_2\theta^4+k_3\theta^6+k_4\theta^8$,
\[
u_n=u_dt_r+2p_1u_dv_d+p_2(\theta^2+2u_d^2)+s_{x1}\theta^2,\quad v_n=v_dt_r+2p_2u_dv_d+p_1(\theta^2+2v_d^2)+s_{y1}\theta^2,
\]
pixel $=(f_xu_n+c_x,\;f_yv_n+c_y)$ with $(0,0)$ at the image corner.

\textbf{Our pinhole camera.} We keep the source focal lengths and principal point, scaled to $518\times350$
($s_x=518/6048$, $s_y=350/4032$), and shift to the pixel-centre convention:
\[
K'=\begin{pmatrix} s_xf_x & 0 & s_xc_x-\tfrac12\\ 0 & s_yf_y & s_yc_y-\tfrac12\\ 0&0&1\end{pmatrix}.
\]
@KEXAMPLE@
Each output pixel is mapped through $K'^{-1}$ and the lens model into the source image, where it covers a
$12\times12$ footprint. The colour is the footprint mean; the depth is the median of its valid laser samples, kept if
at least 2\% of the footprint is valid and the samples span at most 5\% in depth (so depth edges are dropped).
Images and depth go through the same mapping, so the stored $K'$ is exact for the stored pixels.
Poses are unchanged by resampling.

\begin{table}[h]\centering\small
@SCENETABLE@
\caption{Prepared scenes. The last column compares our resampled reference depth with ETH3D's triangulated SfM points
($d$: our depth at the projected point, $z$: the point's depth); it checks the lens mapping and $K'$ together.}
\end{table}

\FloatBarrier
\section*{Samples}
@FIGURES@
\end{document}
"""


if __name__ == "__main__":
    main()

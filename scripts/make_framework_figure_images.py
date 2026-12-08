from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from georeflect.runmeta import run_metadata

CM = 1 / 2.54
CORRECT, WRONG = "#009E73", "#D55E00"


def save_image(img: np.ndarray, path: str) -> None:
    assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8, img.shape
    Image.fromarray(img).save(path)


# New - 2026-12-04: the pair stacked vertically, one line per kept match that has a reference, coloured by its end-point error
def save_kept_matches(z: np.lib.npyio.NpzFile, width_cm: float, gap_px: int, line_pt: float, path: str) -> dict:
    top, bottom = z["image_i"], z["image_j"]
    assert top.shape == bottom.shape and top.dtype == np.uint8, (top.shape, bottom.shape, top.dtype)
    h, w = top.shape[:2]
    canvas = np.full((2 * h + gap_px, w, 3), 255, np.uint8)
    canvas[:h], canvas[h + gap_px:] = top, bottom
    epe, keep, outlier = z["epe"], z["keep"].astype(bool), float(z["outlier_px"])
    assert epe.shape == keep.shape == z["uv_i"].shape[:1] == z["uv_j"].shape[:1], (epe.shape, keep.shape)
    shown = keep & np.isfinite(epe)
    fig = plt.figure(figsize=(width_cm * CM, width_cm * CM * canvas.shape[0] / w))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(canvas, interpolation="lanczos")
    for (xi, yi), (xj, yj), e in zip(z["uv_i"][shown], z["uv_j"][shown], epe[shown]):
        ax.plot([xi, xj], [yi, yj + h + gap_px], color=CORRECT if e <= outlier else WRONG, linewidth=line_pt, solid_capstyle="round")
    ax.set_xlim(0, w)
    ax.set_ylim(canvas.shape[0], 0)
    ax.axis("off")
    fig.savefig(path, dpi=600)
    plt.close(fig)
    measured = np.isfinite(epe)
    return {"matches": int(len(epe)), "with_reference": int(measured.sum()), "wrong_before": int((epe[measured] > outlier).sum()),
            "kept_with_reference": int(shown.sum()), "wrong_after": int((epe[shown] > outlier).sum()), "outlier_px": outlier}


# New - 2026-12-04: the input images and the kept matches of one stored match-corrector example, for the framework figure of the report
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--example", required=True, help="a match example .npz written by scripts/export_corrector_examples.py")
    p.add_argument("--out-root", required=True)
    p.add_argument("--width-cm", type=float, default=2.0, help="printed width of the kept-matches image in the report")
    p.add_argument("--gap-px", type=int, default=14)
    p.add_argument("--line-pt", type=float, default=0.35)
    a = p.parse_args()
    stem = os.path.splitext(os.path.basename(a.example))[0]
    assert stem.startswith("match__"), f"{a.example}: the framework figure shows the matches, use a match example"
    z = np.load(a.example)
    os.makedirs(a.out_root, exist_ok=True)
    base = os.path.join(a.out_root, f"framework_figure__{stem}")
    # 1. the two input images, 2. the matches that the match corrector keeps
    save_image(z["image_i"], f"{base}__image_i.png")
    save_image(z["image_j"], f"{base}__image_j.png")
    counts = save_kept_matches(z, a.width_cm, a.gap_px, a.line_pt, f"{base}__kept_matches.png")
    with open(f"{base}__meta.json", "w") as f:
        json.dump(run_metadata(a.example, {**vars(a), "frames": [int(z["frame_i"]), int(z["frame_j"])], "counts": counts}, None), f, indent=1)
    print(json.dumps({"framework_figure": stem, **counts}), flush=True)


if __name__ == "__main__":
    main()

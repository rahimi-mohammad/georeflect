from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Dict, Iterator, List, Set, Tuple

import numpy as np


# New - 2026-11-09
@dataclass
class ColmapCamera:
    model: str
    width: int
    height: int
    params: np.ndarray


@dataclass
class ColmapImage:
    name: str
    camera_id: int
    R: np.ndarray
    t: np.ndarray
    points2d: np.ndarray  # (P, 3): x, y in corner convention, point3D id (-1 if none)


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    assert q.shape == (4,)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _data_lines(path: str) -> List[str]:
    with open(path) as f:
        return [line.rstrip("\n") for line in f if not line.startswith("#")]


def read_cameras_txt(path: str) -> Dict[int, ColmapCamera]:
    cams = {}
    for line in _data_lines(path):
        if not line.strip():
            continue
        a = line.split()
        cams[int(a[0])] = ColmapCamera(a[1], int(a[2]), int(a[3]), np.array(a[4:], dtype=np.float64))
    return cams


def read_images_txt(path: str) -> List[ColmapImage]:
    lines = _data_lines(path)
    # two lines per image; the 2D-points line may be empty
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) % 2:
        lines.append("")
    images = []
    for head, pts in zip(lines[0::2], lines[1::2]):
        a = head.split()
        assert len(a) >= 10, f"bad image line: {head!r}"
        q = np.array(a[1:5], dtype=np.float64)
        t = np.array(a[5:8], dtype=np.float64)
        p = np.array(pts.split(), dtype=np.float64).reshape(-1, 3)
        images.append(ColmapImage(" ".join(a[9:]), int(a[8]), quat_to_rot(q), t, p))
    return images


def read_points3d_txt(path: str) -> Dict[int, np.ndarray]:
    pts = {}
    for line in _data_lines(path):
        if line.strip():
            a = line.split()
            pts[int(a[0])] = np.array(a[1:4], dtype=np.float64)
    return pts


# New - 2026-11-12
def sfm_depth_ratios(view: ColmapImage, points: Dict[int, np.ndarray], K: np.ndarray, depth: np.ndarray) -> np.ndarray:
    ids = view.points2d[:, 2].astype(np.int64)
    ids = ids[ids >= 0]
    if ids.size == 0:
        return np.zeros(0)
    X = np.stack([points[i] for i in ids if i in points]) @ view.R.T + view.t
    X = X[X[:, 2] > 0]
    uv = (X @ K.T)[:, :2] / X[:, 2:3]
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    h, w = depth.shape
    inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    d = depth[v[inb], u[inb]]
    z = X[inb, 2]
    return d[d > 0] / z[d > 0]


# New - 2026-11-12
def _leading_comments(path: str) -> List[str]:
    out = []
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            out.append(line)
    return out


# New - 2026-11-12
def _image_line_pairs(path: str) -> Iterator[Tuple[str, str]]:
    with open(path) as f:
        data = (line.rstrip("\n") for line in f if not line.startswith("#"))
        for head in data:
            pts = next(data, "")
            if head.strip():
                yield head, pts


# New - 2026-11-12
def filter_images_txt(src: str, dst: str, names: Collection[str]) -> Set[int]:
    want, found, point_ids = set(names), set(), set()
    # "x" refuses an existing dst, which may be a hard link into the source dataset
    with open(dst, "x") as g:
        g.writelines(_leading_comments(src))
        for head, pts in _image_line_pairs(src):
            name = " ".join(head.split()[9:])
            if name not in want:
                continue
            g.write(f"{head}\n{pts}\n")
            found.add(name)
            ids = np.array(pts.split(), dtype=np.float64).reshape(-1, 3)[:, 2].astype(np.int64)
            point_ids.update(int(i) for i in ids[ids >= 0])
    missing = sorted(want - found)
    assert not missing, f"{src} has no image named {missing[:5]} ({len(missing)} missing)"
    return point_ids


# New - 2026-11-12
def filter_points3d_txt(src: str, dst: str, point_ids: Collection[int]) -> int:
    keep, kept = set(point_ids), 0
    with open(src) as f, open(dst, "x") as g:
        for line in f:
            if line.startswith("#"):
                g.write(line)
            elif line.strip() and int(line.split(None, 1)[0]) in keep:
                g.write(line if line.endswith("\n") else line + "\n")
                kept += 1
    return kept

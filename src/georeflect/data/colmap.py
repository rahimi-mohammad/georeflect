from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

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

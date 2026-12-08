from __future__ import annotations

import numpy as np
import pytest

from georeflect.data.skoltech3d import Skoltech3DParams, unpack_float32
from georeflect.data.tum_rgbd import TumParams, camera_to_world_at, nearest, read_list, select_frames, slerp


# New - 2026-12-04
def test_float32_depth_unpacks_from_rgba():
    d = np.array([[0.7, np.nan], [1.25, 0.0]], dtype="<f4")
    rgba = d.view(np.uint8).reshape(2, 2, 4)
    out = unpack_float32(rgba)
    assert out.shape == (2, 2) and out.dtype == np.float32
    assert np.allclose(out[np.isfinite(d)], d[np.isfinite(d)]) and np.isnan(out[0, 1])


def test_skoltech3d_members_per_archive():
    p = Skoltech3DParams(camera="tis_right", light="ambient@best", depth="stl.clean_rec", positions=3)
    m = p.members("dragon")
    assert m["dataset.all.calibration.zip"] == ["dataset/calibration/tis_right/rgb/cameras.txt",
                                                 "dataset/dragon/tis_right/rgb/images.txt"]
    assert m["addons.all.proj_depth.stl.clean_rec@tis_right.undist.zip"][-1] == \
        "addons/dragon/proj_depth/stl.clean_rec@tis_right.undist/0002.png"
    assert m["dataset.dragon.tis_right.rgb.undistorted.zip"][0] == "dataset/dragon/tis_right/rgb/undistorted/ambient@best/0000.png"
    with pytest.raises(AssertionError):
        Skoltech3DParams.from_dict({"camera": "tis_right", "light": "ambient@best", "depth": "stl.clean_rec", "positions": 101})


def test_tum_list_nearest_and_interpolated_pose(tmp_path):
    p = tmp_path / "rgb.txt"
    p.write_text("# color images\n# timestamp filename\n10.00 rgb/10.00.png\n10.10 rgb/10.10.png\n")
    t, files = read_list(str(p))
    assert list(t) == [10.0, 10.1] and files[1] == "rgb/10.10.png"
    stamps = np.array([0.0, 0.01, 0.02])
    assert nearest(0.013, stamps, 0.005) == 1 and nearest(0.5, stamps, 0.02) == -1
    c, s = np.cos(np.pi / 8), np.sin(np.pi / 8)
    gt = np.array([[0, 0, 0, 0, 0, 0, 1.0], [2, 0, 0, 0, 0, s, c], [4, 0, 0, 0, 0, s, c]])
    T = camera_to_world_at(0.005, stamps, gt, 0.02)
    assert np.allclose(T[:3, 3], [1, 0, 0])
    angle = np.degrees(np.arccos((np.trace(T[:3, :3]) - 1) / 2))
    assert angle == pytest.approx(22.5, abs=1e-6)
    assert camera_to_world_at(-1.0, stamps, gt, 0.02) is None and camera_to_world_at(0.005, stamps, gt, 0.005) is None
    q = slerp(np.array([0, 0, 0, 1.0]), np.array([0, 0, s, c]), 1.0)
    assert np.allclose(q, [0, 0, s, c])


def test_tum_frames_are_spaced_and_need_depth_and_pose():
    p = TumParams(camera="freiburg3", frame_spacing_s=0.25, max_depth_gap_s=0.02, max_groundtruth_gap_s=0.05)
    t_rgb = np.arange(0, 2.0, 1 / 30)
    t_depth = t_rgb + 0.005
    t_depth = t_depth[(t_depth < 0.9) | (t_depth > 1.1)]
    t_gt = np.arange(-0.1, 2.1, 0.01)
    gt = np.zeros((len(t_gt), 7))
    gt[:, 6] = 1.0
    chosen = select_frames(t_rgb, t_depth, t_gt, gt, p)
    times = t_rgb[[k for k, _, _ in chosen]]
    assert np.all(np.diff(times) >= 0.25 - 1e-9) and not np.any((times > 0.9) & (times < 1.09))
    assert len(chosen) >= 6

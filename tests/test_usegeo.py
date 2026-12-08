from __future__ import annotations

import os
import re

import numpy as np
import pytest
from PIL import Image

from georeflect.data.datasets import PrepareConfig
from georeflect.data.resample import FootprintConfig
from georeflect.data.usegeo import (DEPTH_KINDS, NEEDED_MEMBERS, ORIGINAL_HW, ROTATIONS, INTRINSICS, Orientation, UseGeo,
                                    correction_ratio, fit_correction_map, interior_pinhole_corner, project_photogrammetric,
                                    read_orientations, world_to_camera)

INTERIOR = np.array([4636.912, 3970.288, -2601.560])
HEADER = "#label X0 Y0 Z0 omega[deg] phi[deg] kappa[deg] c x0 y0 a3 a4 a5 a6 rho0\n"


def _row(name: str, centre, angles, interior=INTERIOR, distortion=(0, 0, 0, 0, 0)) -> str:
    return " ".join([name, *map(str, [*centre, *angles, *interior, *distortion])]) + "\n"


# New - 2026-12-02
def test_omega_phi_kappa_matches_the_export_script_formula():
    om, fi, ka = np.radians([3.1, -7.4, 128.0])
    som, com, sfi, cfi, ska, cka = np.sin(om), np.cos(om), np.sin(fi), np.cos(fi), np.sin(ka), np.cos(ka)
    expected = np.array([[cfi * cka, -cfi * ska, sfi],
                         [com * ska + som * sfi * cka, com * cka - som * sfi * ska, -som * cfi],
                         [som * ska - com * sfi * cka, som * cka + com * sfi * ska, com * cfi]])
    np.testing.assert_allclose(ROTATIONS["omega_phi_kappa"](np.array([om, fi, ka])), expected, atol=1e-12)


def test_opencv_pose_and_pinhole_agree_with_the_photogrammetric_projection():
    rng = np.random.default_rng(0)
    o = Orientation(np.array([12.0, -5.0, 80.0]), np.array([2.5, -4.0, 137.0]), INTERIOR)
    X = np.c_[rng.uniform(-30, 30, (50, 2)), rng.uniform(-3, 3, 50)]
    xy = project_photogrammetric(X, o, "omega_phi_kappa")
    T = world_to_camera(ROTATIONS["omega_phi_kappa"](np.radians(o.angles_deg)), o.centre)
    Y = X @ T[:3, :3].T + T[:3, 3]
    assert np.all(Y[:, 2] > 0), "points below a camera that looks down must be in front of it"
    fx, fy, cx, cy = interior_pinhole_corner(o)
    np.testing.assert_allclose(fx * Y[:, 0] / Y[:, 2] + cx, xy[:, 0] + 0.5, atol=1e-6)
    np.testing.assert_allclose(fy * Y[:, 1] / Y[:, 2] + cy, -xy[:, 1] + 0.5, atol=1e-6)


def test_nadir_camera_puts_east_right_and_north_up():
    T = world_to_camera(np.eye(3), np.array([0.0, 0.0, 100.0]))
    east, north = T[:3, :3] @ [10.0, 0, -100], T[:3, :3] @ [0, 10.0, -100]
    assert east[0] > 0 and abs(east[1]) < 1e-9 and north[1] < 0 and east[2] == pytest.approx(100.0)


def test_range_becomes_z_depth():
    params, hw = np.array([150.0, 150.0, 101.3, 64.8]), (120, 200)
    ratio = correction_ratio(params, hw)
    assert ratio.max() <= 1 and ratio[64, 100] == pytest.approx(1.0, abs=1e-4)
    np.testing.assert_allclose(DEPTH_KINDS["range"](50.0 / ratio, params), 50.0, rtol=1e-12)
    np.testing.assert_array_equal(DEPTH_KINDS["z"](np.full(hw, 7.0), params), 7.0)


@pytest.mark.parametrize("rounding,fn", [("nearest", np.rint), ("down", np.floor)])
def test_correction_map_fit_recovers_the_camera(rounding, fn):
    params, hw = np.array([180.0, 180.0, 147.6, 101.2]), (220, 330)
    dn = fn(255.0 * correction_ratio(params, hw)).astype(np.uint8)
    fitted, agree = fit_correction_map(dn, rounding)
    np.testing.assert_allclose(fitted, params, rtol=0.01, atol=1.0)
    assert agree["dn_exact_share"] > 0.8


def test_orientation_file_is_read_and_distortion_is_refused(tmp_path):
    path = tmp_path / "Image_orientations_dataset1.xyz"
    path.write_text(HEADER + _row("a_DxO.jpg", [498017.8, 4379490.5, 190.2], [-0.002, 1.75, -108.0]))
    o = read_orientations(str(path))["a_DxO"]
    np.testing.assert_allclose(o.centre, [498017.8, 4379490.5, 190.2])
    np.testing.assert_allclose(interior_pinhole_corner(o), [4636.912, 4636.912, 3970.788, 2602.06])
    path.write_text(HEADER + _row("a_DxO.jpg", [0, 0, 0], [0, 0, 0], distortion=(1e-3, 0, 0, 0, 0)))
    with pytest.raises(AssertionError, match="distortion"):
        read_orientations(str(path))


def test_only_the_needed_archive_members_are_selected():
    wanted = [re.compile(r) for r in NEEDED_MEMBERS]
    keep = ["Dataset-1/Depth_resized/depth_maps/x_depth_res.tiff", "Dataset-2/Depth_resized/undistorted_images/x_res.jpg",
            "Dataset-1/Depth_resized/correction_area_1.tiff", "Dataset-3/Image_orientations_dataset3.xyz",
            "Dataset-1/Camera_Inputs/tp.txt", "Dataset-1/Camera_Inputs/Metashape_outputs_images/x_obs.txt"]
    drop = ["Dataset-1/Undistorted_images_full_res/x.jpg", "Dataset-1/Camera_Inputs/Metashape_outputs_images/x.jpg",
            "Dataset-3/Camera_Inputs/metaShape2stripAdjust.py", "Dataset-1/LiDAR_ODM_files/strip1.odm", "Dataset-1/x.las"]
    assert all(any(r.fullmatch(p) for r in wanted) for p in keep)
    assert not any(any(r.fullmatch(p) for r in wanted) for p in drop)


def test_prepare_turns_range_maps_of_flat_ground_into_constant_z(tmp_path):
    hw, height = (66, 99), 80.0
    folder = tmp_path / "data" / "Dataset-1"
    (folder / "Depth_resized" / "depth_maps").mkdir(parents=True)
    (folder / "Depth_resized" / "undistorted_images").mkdir(parents=True)
    centres = {"a_DxO": [498000.0, 4379000.0, height], "b_DxO": [498010.0, 4379000.0, height]}
    (folder / "Image_orientations_dataset1.xyz").write_text(HEADER + "".join(_row(n + ".jpg", c, [0, 0, 90]) for n, c in centres.items()))
    o = Orientation(np.zeros(3), np.zeros(3), INTERIOR)
    params = INTRINSICS["orientation_file"](str(folder), o, hw)
    np.testing.assert_allclose(params[:2], INTERIOR[0] * np.array([hw[1] / ORIGINAL_HW[1], hw[0] / ORIGINAL_HW[0]]))
    rng = np.random.default_rng(0)
    for n in centres:
        Image.fromarray((height / correction_ratio(params, hw)).astype(np.float32)).save(folder / "Depth_resized" / "depth_maps" / f"{n}_depth_res.tiff")
        Image.fromarray(rng.integers(0, 255, (*hw, 3), dtype=np.uint8)).save(folder / "Depth_resized" / "undistorted_images" / f"{n}_res.jpg")
    cfg = PrepareConfig(dataset="usegeo", scenes=["dataset_1"], url_template="", archive_subdirs={}, image_width=42, size_multiple=14,
                        footprint=FootprintConfig(0.02, 0.05, 32),
                        dataset_params={"intrinsics": "orientation_file", "depth_kind": "range", "rotation": "omega_phi_kappa"})
    adapter = UseGeo()
    raw = adapter.fetch("dataset_1", str(tmp_path), cfg)
    assert os.path.samefile(raw, folder)
    ps = adapter.prepare(raw, "dataset_1", cfg)
    assert ps.frame_names == ["a_DxO", "b_DxO"] and ps.images.shape == (2, 28, 42, 3)
    valid = ps.gt_depth > 0
    assert valid.mean() > 0.9
    np.testing.assert_allclose(ps.gt_depth[valid], height, rtol=1e-4)
    assert ps.meta["world_origin"] == [498005.0, 4379000.0, height]
    # the camera centres sit 5 m either side of the origin, so float32 poses keep their precision
    for T, dx in zip(ps.gt_T.astype(np.float64), (-5.0, 5.0)):
        np.testing.assert_allclose(-T[:3, :3].T @ T[:3, 3], [dx, 0.0, 0.0], atol=1e-4)

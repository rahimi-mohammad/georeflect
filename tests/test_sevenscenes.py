from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
import zipfile

import numpy as np
import pytest
from PIL import Image

from georeflect.data.datasets import DATASETS, PrepareConfig
from georeflect.data.remote_stream import PrefetchReader
from georeflect.data.resample import FootprintConfig
from georeflect.data.sevenscenes import (DEPTH_FILE, DEPTH_SUMMARY, REFERENCE_DEPTHS, SEQUENCE_SUMMARY, SPLIT_SUMMARY, SevenScenes,
                                         SevenScenesParams, extract_depth_members, extract_sequence, nearest_rotation, parse_split,
                                         read_pose, read_rendered_depth)
from georeflect.data.tuples import TuplesConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREPARED = "sevenscenes_width_518__frame_step_20__split_train__depth_dsacstar_rendered"
PREPARE_CONFIG = os.path.join(ROOT, "configs", "prepare", f"{PREPARED}.json")
TUPLES_CONFIG = os.path.join(ROOT, "configs", "tuples",
                             f"{PREPARED}__n_2__overlap_pct_5_15__15_35__40_60__65_85__85_100__300_pairs_each__seed_0.json")
PARAMS = {"frame_step": 20, "split": "train", "depth": "dsacstar_rendered"}
SRC = REFERENCE_DEPTHS["dsacstar_rendered"]
MEMBER = "7scenes_{scene}/{split}/depth/seq{seq:02d}_frame-{frame:06d}.pose.depth.tiff"


def _pose(angle_deg: float, centre) -> np.ndarray:
    a = np.radians(angle_deg)
    c2w = np.eye(4)
    c2w[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    c2w[:3, 3] = centre
    return c2w


def _content(seq: int, frame: int) -> bytes:
    return f"{seq}/{frame}".encode()


def _tar_gz(members) -> io.BytesIO:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            if data is None:
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    buf.seek(0)
    return buf


# New - 2026-12-05
def test_configs_parse_and_name_each_other():
    cfg = PrepareConfig.from_json(PREPARE_CONFIG)
    assert cfg.dataset == "sevenscenes" and "sevenscenes" in DATASETS
    assert cfg.scenes == ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]
    assert SevenScenesParams.from_dict(cfg.dataset_params) == SevenScenesParams(**PARAMS)
    assert cfg.url_template.format(scene="chess").endswith("/chess.zip")
    assert TuplesConfig.from_json(TUPLES_CONFIG).prepared == PREPARED


def test_params_reject_unknown_choices():
    for bad in ({"split": "val"}, {"depth": "kinect_raw"}, {"frame_step": 0}):
        with pytest.raises(AssertionError):
            SevenScenesParams.from_dict({**PARAMS, **bad})
    with pytest.raises(AssertionError):
        SevenScenesParams.from_dict({k: v for k, v in PARAMS.items() if k != "split"})


def test_split_files_and_depth_member_names_parse():
    assert parse_split("sequence1\r\nsequence10\r\n") == [1, 10]
    assert parse_split("sequence2\r\nsequence6\r\nsequence7\r\nsequence9") == [2, 6, 7, 9]
    with pytest.raises(AssertionError):
        parse_split("seq1\r\n")
    m = SRC.member.fullmatch("7scenes_chess/train/depth/seq04_frame-000709.pose.depth.tiff")
    assert (m["scene"], m["split"], int(m["seq"]), int(m["frame"])) == ("chess", "train", 4, 709)
    assert SRC.member.fullmatch("7scenes_chess/train/depth") is None
    assert SRC.member.fullmatch("7scenes_chess/train/depth/../seq04_frame-000709.pose.depth.tiff") is None


def test_pose_and_rendered_depth_read(tmp_path):
    c2w = _pose(30.0, [0.5, -0.2, 1.0])
    np.savetxt(tmp_path / "a.pose.txt", c2w, delimiter="\t")
    np.testing.assert_allclose(read_pose(str(tmp_path / "a.pose.txt")), c2w, atol=1e-12)
    R = c2w[:3, :3].copy()
    c2w[0, 3] = np.inf
    np.savetxt(tmp_path / "b.pose.txt", c2w, delimiter="\t")
    assert read_pose(str(tmp_path / "b.pose.txt")) is None
    Q, deviation = nearest_rotation(R + 1e-4 * np.random.default_rng(0).standard_normal((3, 3)))
    np.testing.assert_allclose(Q.T @ Q, np.eye(3), atol=1e-12)
    assert np.linalg.det(Q) > 0 and 1e-5 < deviation < 1e-3 and np.abs(Q - R).max() < 1e-3
    assert nearest_rotation(np.diag([2.0, 1.0, 1.0]))[1] == pytest.approx(1.0)
    assert nearest_rotation(np.diag([1.0, 1.0, -1.0]))[1] > 0.5
    mm = np.zeros((480, 640), np.float32)
    mm[:240] = 1500.0
    mm[240:, :320] = 2.5e6
    Image.fromarray(mm).save(tmp_path / "d.tiff")
    d = read_rendered_depth(str(tmp_path / "d.tiff"), SRC)
    assert d.dtype == np.float32 and d.shape == (480, 640)
    np.testing.assert_allclose(d[:240], 1.5)
    assert not d[240:].any()


def test_depth_archive_stream_keeps_every_nth_frame_of_the_asked_scenes(tmp_path):
    members = [("7scenes_chess", None), ("7scenes_chess/train", None), ("7scenes_chess/train/depth", None)]
    members += [(MEMBER.format(scene="chess", split="train", seq=1, frame=k), _content(1, k)) for k in (7, 0, 12, 5, 10, 3)]
    members += [(MEMBER.format(scene="chess", split="train", seq=2, frame=k), _content(2, k)) for k in range(4)]
    members += [(MEMBER.format(scene="chess", split="test", seq=3, frame=0), b"test"),
                (MEMBER.format(scene="fire", split="train", seq=1, frame=0), b"fire"), ("7scenes_chess/README.txt", b"text")]
    counts = extract_depth_members(_tar_gz(members), SRC, {"chess"}, "train", 5, str(tmp_path))
    assert counts == {"chess": {1: 3, 2: 1}}
    assert sorted(os.listdir(tmp_path)) == ["chess"]
    folder = tmp_path / "chess" / "rendered_depth"
    assert sorted(os.listdir(folder)) == ["seq-01", "seq-02"]
    assert sorted(os.listdir(folder / "seq-01")) == [f"frame-{k:06d}.depth.tiff" for k in (0, 5, 10)]
    assert sorted(os.listdir(folder / "seq-02")) == ["frame-000000.depth.tiff"]
    assert (tmp_path / "chess" / DEPTH_FILE.format(seq=1, frame=10)).read_bytes() == _content(1, 10)


def test_prefetch_reader_returns_the_stream_in_order_and_its_md5():
    data = np.random.default_rng(0).integers(0, 256, 300_007, dtype=np.uint8).tobytes()
    calls = []

    def fetch(start: int, n: int) -> bytes:
        calls.append((start, n))
        return data[start:start + n]

    reader = PrefetchReader(fetch, len(data), chunk_bytes=4096, connections=3)
    with io.BufferedReader(reader, buffer_size=1000) as f:
        assert f.read(12_345) == data[:12_345]
        assert reader.drain() == hashlib.md5(data).hexdigest()
    assert sorted(calls) == [(s, min(4096, len(data) - s)) for s in range(0, len(data), 4096)]
    with io.BufferedReader(PrefetchReader(fetch, len(data), 5000, 2), buffer_size=777) as f:
        assert f.read() == data


def test_sequence_zip_inside_a_scene_zip_gives_every_nth_frame(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        for k in range(12):
            z.writestr(f"seq-02/frame-{k:06d}.color.png", f"colour {k}")
            z.writestr(f"seq-02/frame-{k:06d}.depth.png", "raw kinect depth")
            z.writestr(f"seq-02/frame-{k:06d}.pose.txt", f"pose {k}", compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp_path / "heads.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("heads/TrainSplit.txt", "sequence2\r\n")
        z.writestr("heads/seq-02.zip", inner.getvalue())
    folder = tmp_path / "raw" / "heads"
    folder.mkdir(parents=True)
    with zipfile.ZipFile(tmp_path / "heads.zip") as outer:
        assert parse_split(outer.read("heads/TrainSplit.txt").decode()) == [2]
        assert extract_sequence(outer, "heads", 2, 5, str(folder)) == 3
    assert sorted(os.listdir(folder)) == ["seq-02"]
    expected = [f"frame-{k:06d}.{kind}" for k in (0, 5, 10) for kind in ("color.png", "pose.txt")] + ["kept_frames.json"]
    assert sorted(os.listdir(folder / "seq-02")) == sorted(expected)
    assert (folder / "seq-02" / "frame-000010.pose.txt").read_text() == "pose 10"
    assert json.loads((folder / SEQUENCE_SUMMARY.format(seq=2)).read_text()) == {"frames_in_sequence": 12, "kept_frames": [0, 5, 10]}


def test_fetch_needs_the_shared_depth_and_skips_a_finished_depth_pass(tmp_path):
    cfg = PrepareConfig.from_json(PREPARE_CONFIG)
    with pytest.raises(AssertionError, match="fetch_shared_raw"):
        SevenScenes().fetch("chess", str(tmp_path), cfg)
    (tmp_path / "chess").mkdir()
    (tmp_path / "chess" / DEPTH_SUMMARY).write_text("{}")
    SevenScenes().fetch_shared(["chess"], str(tmp_path), cfg)


def test_prepare_turns_the_raw_layout_into_a_scene(tmp_path):
    folder = tmp_path / "chess"
    (folder / "seq-01").mkdir(parents=True)
    kept = [0, 10, 20]
    (folder / DEPTH_SUMMARY).write_text(json.dumps({**PARAMS, "frames_per_sequence": {"1": 2}}))
    (folder / SPLIT_SUMMARY).write_text(json.dumps({"split": "train", "sequences": [1]}))
    (folder / SEQUENCE_SUMMARY.format(seq=1)).write_text(json.dumps({"frames_in_sequence": 30, "kept_frames": kept}))
    rng = np.random.default_rng(0)
    for k, centre in zip(kept, ([0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.6, 0.0, 0.0])):
        Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)).save(folder / f"seq-01/frame-{k:06d}.color.png")
        np.savetxt(folder / f"seq-01/frame-{k:06d}.pose.txt", _pose(10.0 * k, centre))
        if k < 20:
            depth_path = folder / DEPTH_FILE.format(seq=1, frame=k)
            depth_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((480, 640), 2000.0, np.float32)).save(depth_path)
    cfg = PrepareConfig(dataset="sevenscenes", scenes=["chess"], url_template="https://example.invalid/{scene}.zip",
                        archive_subdirs={}, image_width=518, size_multiple=14, footprint=FootprintConfig(0.02, 0.05, 32),
                        dataset_params=dict(PARAMS))
    ps = SevenScenes().prepare(str(folder), "chess", cfg)
    assert ps.frame_names == ["seq-01_frame-000000", "seq-01_frame-000010"] and ps.images.shape == (2, 392, 518, 3)
    expected_K = [[525 * 518 / 640, 0, 320.5 * 518 / 640 - 0.5], [0, 525 * 392 / 480, 240.5 * 392 / 480 - 0.5], [0, 0, 1]]
    np.testing.assert_allclose(ps.K[1], expected_K, rtol=1e-6)
    assert (ps.gt_depth > 0).mean() > 0.99
    np.testing.assert_allclose(ps.gt_depth[ps.gt_depth > 0], 2.0, rtol=1e-6)
    T = ps.gt_T[1].astype(np.float64)
    np.testing.assert_allclose(-T[:3, :3].T @ T[:3, 3], [0.3, 0.0, 0.0], atol=1e-6)
    assert ps.meta["frames_kept"] == 2 and ps.meta["frames_in_sequences"] == 30 and ps.meta["frames_without_rendered_depth"] == 1
    assert ps.meta["rotation_deviation_max"] < 1e-9
    assert ps.meta["camera_step_median_m"] == pytest.approx(0.3)

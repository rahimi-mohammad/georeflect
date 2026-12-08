from __future__ import annotations

import dataclasses
import io
import json
import os
import re
import shutil
import tarfile
import time
import zipfile
from dataclasses import dataclass, fields
from typing import IO, Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from PIL import Image

from georeflect.data.cameras import corner_to_center_K, scaled_pinhole_corner, vggt_output_hw
from georeflect.data.datasets import DATASETS, PrepareConfig
from georeflect.data.remote_stream import PrefetchReader, http_range_fetcher, range_total_size
from georeflect.data.remote_zip import HttpRangeFile, new_session, remote_size
from georeflect.data.resample import resample_view
from georeflect.data.scene import PreparedScene
from georeflect.registry import Registry

# New - 2026-12-05: colour camera as DSAC* uses it (one focal length, principal point at pixel (W/2, H/2)), pixel-centre convention
INTRINSICS_CENTRE = (525.0, 525.0, 320.0, 240.0)
SOURCE_HW = (480, 640)
SPLIT_FILES = {"train": "TrainSplit.txt", "test": "TestSplit.txt"}
SPLIT_MEMBER = "{scene}/{split_file}"
SEQUENCE_ZIP = "{scene}/seq-{seq:02d}.zip"
COLOR_MEMBER = "seq-{seq:02d}/frame-{frame:06d}.color.png"
POSE_MEMBER = "seq-{seq:02d}/frame-{frame:06d}.pose.txt"
COLOR_NAME = re.compile(r"seq-(\d{2})/frame-(\d{6})\.color\.png")
DEPTH_FILE = "rendered_depth/seq-{seq:02d}/frame-{frame:06d}.depth.tiff"
DEPTH_SUMMARY = "rendered_depth_summary.json"
SEQUENCE_SUMMARY = "seq-{seq:02d}/kept_frames.json"
SPLIT_SUMMARY = "split_sequences.json"
FRAME_NAME = "seq-{seq:02d}_frame-{frame:06d}"
TIMEOUT_S, RETRIES = 120.0, 5
ZIP_READ_BYTES = 1 << 24
TAR_READ_BYTES = 1 << 20
DEPTH_CHUNK_BYTES, DEPTH_CONNECTIONS = 1 << 25, 4
PROGRESS_MEMBERS = 2000
MAX_ROTATION_DEVIATION = 1e-2


# New - 2026-12-05
@dataclass(frozen=True)
class DepthArchive:
    url: str
    size_bytes: int
    md5: str
    member: re.Pattern
    units_per_m: float
    max_valid_m: float


REFERENCE_DEPTHS: Registry[DepthArchive] = Registry("7-Scenes reference depth")
# heiDATA doi:10.11588/data/N07HKC/4PLEEJ, CC BY 4.0: train split only, rendered at the pose.txt camera; gbrecs=true logs no download per range
REFERENCE_DEPTHS.register("dsacstar_rendered")(DepthArchive(
    url="https://heidata.uni-heidelberg.de/api/access/datafile/:persistentId?persistentId=doi:10.11588/data/N07HKC/4PLEEJ&gbrecs=true",
    size_bytes=30458267947, md5="36280e6a0c176a7bf964cf63b1527fd0",
    member=re.compile(r"7scenes_(?P<scene>[a-z]+)/(?P<split>[a-z]+)/depth/seq(?P<seq>\d{2})_frame-(?P<frame>\d{6})\.pose\.depth\.tiff"),
    units_per_m=1000.0, max_valid_m=1000.0))  # float32 TIFF in mm; 0 and above 1000 m mean no surface (DSAC* dataset.py)


# New - 2026-12-05
@dataclass(frozen=True)
class SevenScenesParams:
    frame_step: int
    split: str
    depth: str

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SevenScenesParams":
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"dataset_params keys {sorted(d)} != expected {sorted(names)}"
        p = cls(**d)
        assert isinstance(p.frame_step, int) and p.frame_step >= 1, p
        assert p.split in SPLIT_FILES, f"unknown split '{p.split}'; known: {sorted(SPLIT_FILES)}"
        assert p.depth in REFERENCE_DEPTHS, f"unknown reference depth '{p.depth}'; known: {REFERENCE_DEPTHS.names()}"
        return p


def parse_split(text: str) -> List[int]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    found = [re.fullmatch(r"sequence(\d+)", line) for line in lines]
    assert lines and all(found), f"unexpected split file lines {lines}"
    return sorted(int(m.group(1)) for m in found)


def read_pose(path: str) -> Optional[np.ndarray]:
    # camera to world in metres; KinectFusion tracked the depth sensor, and DSAC* rendered the reference depth at this pose
    c2w = np.loadtxt(path, dtype=np.float64)
    assert c2w.shape == (4, 4), f"{path}: shape {c2w.shape}"
    if not np.isfinite(c2w).all():
        return None
    assert np.allclose(c2w[3], [0, 0, 0, 1]), f"{path}: last row {c2w[3]}"
    return c2w


def nearest_rotation(R: np.ndarray) -> Tuple[np.ndarray, float]:
    # the stored rotations are about 1e-4 away from orthonormal
    assert R.shape == (3, 3), R.shape
    U, _, Vt = np.linalg.svd(R)
    Q = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    return Q, float(np.abs(R - Q).max())


def read_rendered_depth(path: str, src: DepthArchive) -> np.ndarray:
    with Image.open(path) as im:
        raw = np.asarray(im, dtype=np.float32)
    assert raw.shape == SOURCE_HW, f"{path}: shape {raw.shape}"
    d = raw / np.float32(src.units_per_m)
    return np.where(np.isfinite(d) & (d > 0) & (d <= src.max_valid_m), d, 0).astype(np.float32)


def extract_depth_members(fileobj: IO[bytes], src: DepthArchive, scenes: Set[str], split: str, frame_step: int,
                          raw_root: str) -> Dict[str, Dict[int, int]]:
    # member names are only matched, never used as paths
    counts: Dict[str, Dict[int, int]] = {s: {} for s in scenes}
    t0, seen = time.time(), 0
    with tarfile.open(fileobj=fileobj, mode="r|gz", bufsize=TAR_READ_BYTES) as tar:
        for info in tar:
            seen += 1
            m = src.member.fullmatch(info.name)
            if m and info.isfile() and m["scene"] in scenes and m["split"] == split and int(m["frame"]) % frame_step == 0:
                seq, frame = int(m["seq"]), int(m["frame"])
                dst = os.path.join(raw_root, m["scene"], DEPTH_FILE.format(seq=seq, frame=frame))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with tar.extractfile(info) as f_in, open(dst + ".part", "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
                os.replace(dst + ".part", dst)
                counts[m["scene"]][seq] = counts[m["scene"]].get(seq, 0) + 1
            if seen % PROGRESS_MEMBERS == 0:
                kept = sum(sum(c.values()) for c in counts.values())
                print(f"  {seen} members, {kept} kept, {fileobj.tell() / 1e9:.1f} GB read, {time.time() - t0:.0f} s", flush=True)
    return counts


def extract_sequence(outer: zipfile.ZipFile, scene: str, seq: int, frame_step: int, folder: str) -> int:
    # the sequence zip is deflated inside the scene zip, so it is inflated whole and read locally
    inner_path = os.path.join(folder, f"seq-{seq:02d}.zip")
    with outer.open(SEQUENCE_ZIP.format(scene=scene, seq=seq)) as src, open(inner_path + ".part", "wb") as dst:
        shutil.copyfileobj(src, dst, ZIP_READ_BYTES)
    os.replace(inner_path + ".part", inner_path)
    with zipfile.ZipFile(inner_path) as inner:
        frames = sorted(int(m.group(2)) for m in map(COLOR_NAME.fullmatch, inner.namelist()) if m and int(m.group(1)) == seq)
        assert frames, f"{scene} seq-{seq:02d}: no colour frames"
        kept = [k for k in frames if k % frame_step == 0]
        for k in kept:
            for member in (COLOR_MEMBER, POSE_MEMBER):
                name = member.format(seq=seq, frame=k)
                dst_path = os.path.join(folder, name)
                os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                with open(dst_path, "wb") as f:
                    f.write(inner.read(name))
    os.remove(inner_path)
    with open(os.path.join(folder, SEQUENCE_SUMMARY.format(seq=seq)), "w") as f:
        json.dump({"frames_in_sequence": len(frames), "kept_frames": kept}, f)
    return len(kept)


# New - 2026-12-05
@DATASETS.register("sevenscenes")
class SevenScenes:
    raw_is_temporary = True
    camera_model = "PINHOLE"

    # one pass over the depth archive, which holds every scene, before the per-scene preparation
    def fetch_shared(self, scenes: List[str], raw_root: str, cfg: PrepareConfig) -> None:
        p = SevenScenesParams.from_dict(cfg.dataset_params)
        src = REFERENCE_DEPTHS[p.depth]
        todo = sorted(s for s in scenes if not os.path.isfile(os.path.join(raw_root, s, DEPTH_SUMMARY)))
        if not todo:
            print(f"  rendered depth of {scenes} already in {raw_root}", flush=True)
            return
        size = range_total_size(src.url, TIMEOUT_S, RETRIES)
        assert size == src.size_bytes, f"{src.url}: {size} bytes, expected {src.size_bytes}; the archive changed, update REFERENCE_DEPTHS"
        t0 = time.time()
        reader = PrefetchReader(http_range_fetcher(src.url, TIMEOUT_S, RETRIES), size, DEPTH_CHUNK_BYTES, DEPTH_CONNECTIONS)
        with io.BufferedReader(reader, buffer_size=TAR_READ_BYTES) as f:
            counts = extract_depth_members(f, src, set(todo), p.split, p.frame_step, raw_root)
            md5 = reader.drain()
        assert md5 == src.md5, f"{src.url}: md5 {md5} != {src.md5}; the download was corrupted, rerun this step"
        for s in todo:
            assert counts[s], f"{s}: no rendered depth for split '{p.split}' in the archive"
            with open(os.path.join(raw_root, s, DEPTH_SUMMARY), "w") as f:
                json.dump({"depth": p.depth, "split": p.split, "frame_step": p.frame_step,
                           "frames_per_sequence": {str(k): v for k, v in sorted(counts[s].items())}}, f, indent=1)
            print(f"  {s}: {sum(counts[s].values())} depth maps from sequences {sorted(counts[s])}", flush=True)
        seconds = time.time() - t0
        print(f"  {size / 1e9:.1f} GB streamed in {seconds:.0f} s ({size / 1e6 / seconds:.0f} MB/s), md5 ok", flush=True)

    def fetch(self, scene: str, raw_root: str, cfg: PrepareConfig) -> str:
        assert "{scene}" in cfg.url_template, "sevenscenes needs url_template with {scene}"
        p = SevenScenesParams.from_dict(cfg.dataset_params)
        folder = os.path.join(raw_root, scene)
        assert os.path.isfile(os.path.join(folder, DEPTH_SUMMARY)), \
            f"no rendered depth for {scene} in {folder}: run scripts/fetch_shared_raw.py with this config and --raw-root {raw_root} first"
        url = cfg.url_template.format(scene=scene)
        session = new_session()
        remote = HttpRangeFile(session, url, remote_size(session, url, TIMEOUT_S), TIMEOUT_S)
        with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=ZIP_READ_BYTES)) as outer:
            split_file = SPLIT_MEMBER.format(scene=scene, split_file=SPLIT_FILES[p.split])
            sequences = parse_split(outer.read(split_file).decode())
            with open(os.path.join(folder, SPLIT_SUMMARY), "w") as f:
                json.dump({"split": p.split, "sequences": sequences}, f)
            for seq in sequences:
                if os.path.isfile(os.path.join(folder, SEQUENCE_SUMMARY.format(seq=seq))):
                    continue
                t0 = time.time()
                n = extract_sequence(outer, scene, seq, p.frame_step, folder)
                print(f"  {scene} seq-{seq:02d}: {n} frames kept, {time.time() - t0:.0f} s", flush=True)
        return folder

    def prepare(self, raw_scene_dir: str, scene: str, cfg: PrepareConfig) -> PreparedScene:
        p = SevenScenesParams.from_dict(cfg.dataset_params)
        src = REFERENCE_DEPTHS[p.depth]
        with open(os.path.join(raw_scene_dir, SPLIT_SUMMARY)) as f:
            sequences = json.load(f)["sequences"]
        fx, fy, cx, cy = INTRINSICS_CENTRE
        params = np.array([fx, fy, cx + 0.5, cy + 0.5])
        dst_hw = vggt_output_hw(SOURCE_HW, cfg.image_width, cfg.size_multiple)
        K_corner = scaled_pinhole_corner(torch.as_tensor(params), SOURCE_HW, dst_hw)
        K = corner_to_center_K(K_corner).numpy()
        names, imgs, deps, Ts, valid, steps, no_pose, no_depth, deviations = [], [], [], [], [], [], [], [], []
        frames_total = 0
        for seq in sequences:
            with open(os.path.join(raw_scene_dir, SEQUENCE_SUMMARY.format(seq=seq))) as f:
                s = json.load(f)
            frames_total += s["frames_in_sequence"]
            previous = None
            for k in s["kept_frames"]:
                name = FRAME_NAME.format(seq=seq, frame=k)
                depth_path = os.path.join(raw_scene_dir, DEPTH_FILE.format(seq=seq, frame=k))
                if not os.path.isfile(depth_path):
                    no_depth.append(name)
                    continue
                c2w = read_pose(os.path.join(raw_scene_dir, POSE_MEMBER.format(seq=seq, frame=k)))
                if c2w is None:
                    no_pose.append(name)
                    continue
                c2w[:3, :3], deviation = nearest_rotation(c2w[:3, :3])
                assert deviation < MAX_ROTATION_DEVIATION, f"{name}: rotation is {deviation:.1e} away from orthonormal"
                deviations.append(deviation)
                with Image.open(os.path.join(raw_scene_dir, COLOR_MEMBER.format(seq=seq, frame=k))) as im:
                    rgb = np.asarray(im.convert("RGB"))
                assert rgb.shape[:2] == SOURCE_HW, f"{name}: colour image {rgb.shape}"
                depth = read_rendered_depth(depth_path, src)
                img, dep = resample_view(rgb, depth, self.camera_model, params, K_corner, dst_hw, cfg.footprint)
                names.append(name), imgs.append(img), deps.append(dep), Ts.append(np.linalg.inv(c2w))
                valid.append(float(np.mean(depth > 0)))
                if previous is not None:
                    steps.append(float(np.linalg.norm(c2w[:3, 3] - previous[:3, 3])))
                previous = c2w
        assert len(names) >= 2, f"{scene}: only {len(names)} frames have rendered depth and a finite pose"
        for missing, what in ((no_depth, "rendered depth"), (no_pose, "a finite pose")):
            if missing:
                print(f"  warning: {scene}: {len(missing)} frames without {what} left out, e.g. {missing[:3]}", flush=True)
        D = np.stack(deps)
        meta = {"source_hw": list(SOURCE_HW), "camera_model": self.camera_model, **dataclasses.asdict(p),
                "fx_source_px": fx, "sequences": [f"seq-{q:02d}" for q in sequences], "sequences_used": len(sequences),
                "frames_in_sequences": frames_total, "frames_kept": len(names), "frames_without_rendered_depth": len(no_depth),
                "frames_without_finite_pose": len(no_pose), "rotation_deviation_max": float(max(deviations)),
                "source_depth_valid_share_median": float(np.median(valid)),
                "camera_step_median_m": float(np.median(steps)) if steps else None,
                "depth_median_m": float(np.median(D[D > 0])) if (D > 0).any() else None}
        print(f"  {scene}: {len(names)} of {frames_total} frames from {len(sequences)} sequences, depth valid {np.mean(D > 0):.3f}",
              flush=True)
        return PreparedScene("sevenscenes", scene, names, np.stack(imgs), np.repeat(K[None], len(names), 0), D, np.stack(Ts), meta)

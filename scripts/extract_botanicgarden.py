from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
import zipfile
from dataclasses import dataclass, fields
from typing import Dict

import numpy as np
from PIL import Image

from georeflect.data.botanicgarden import POINTS_FILE, SEQUENCE_FILE, TIMES_FILE, camera_params, rigid_matrix
from georeflect.data.datasets import download, download_in_ranges, md5_of
from georeflect.data.lidar_depth import Trajectory
from georeflect.data.rosbag1 import (IMAGE_DECODERS, bag_topics, cloud_points, decode_livox_custom, decode_point_cloud2,
                                     read_messages, read_poses)
from georeflect.runmeta import run_metadata

LIDAR_TYPES = {"sensor_msgs/PointCloud2": lambda d: cloud_points(*decode_point_cloud2(d)[::-1]),
               "livox_ros_driver/CustomMsg": lambda d: decode_livox_custom(d)[1:]}


# New - 2026-11-30
@dataclass(frozen=True)
class ExtractConfig:
    dataset: str
    sequences: Dict[str, dict]
    poses_url: str
    poses_md5: str
    calibration_url: str
    calibration_md5: str
    camera: str
    image_topic: str
    lidar_topics: Dict[str, str]
    pose_topic: str
    frame_spacing_m: float
    max_azimuth_deg: float
    connections: int

    @classmethod
    def from_json(cls, path: str) -> "ExtractConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


def small_archive(url: str, md5: str, dst: str) -> str:
    download(url, dst, retries=8)
    assert md5_of(dst) == md5, f"{dst}: checksum differs from the data record"
    out = os.path.splitext(dst)[0]
    with zipfile.ZipFile(dst) as z:
        z.extractall(out)
    return out


def reference_trajectory(path: str, topic: str) -> Trajectory:
    t, p, q = read_poses(path, topic)
    ok = np.isfinite(q).all(1) & np.isfinite(p).all(1)
    ok &= np.r_[True, np.diff(t) > 0]
    print(f"{os.path.basename(path)}: {len(t)} poses, {int((~ok).sum())} without a valid rotation dropped", flush=True)
    return Trajectory(t[ok], p[ok], q[ok])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--raw-root", required=True, help="the bags are downloaded here and deleted after extraction")
    p.add_argument("--out-root", required=True)
    p.add_argument("--sequences", nargs="*", default=None)
    a = p.parse_args()
    cfg = ExtractConfig.from_json(a.config)
    name = os.path.splitext(os.path.basename(a.config))[0]
    sequences = a.sequences or sorted(cfg.sequences)
    assert set(sequences) <= set(cfg.sequences), sequences
    os.makedirs(a.raw_root, exist_ok=True)
    print(json.dumps({"extract": name, "sequences": sequences}), flush=True)
    # 1. calibration and reference poses
    calib = small_archive(cfg.calibration_url, cfg.calibration_md5, os.path.join(a.raw_root, "calib_params.zip"))
    poses = small_archive(cfg.poses_url, cfg.poses_md5, os.path.join(a.raw_root, "gt_poses.zip"))
    with open(os.path.join(calib, "camera_intrinsics", f"dalsa_{cfg.camera}_down.yaml")) as f:
        params, hw = camera_params(f.read())
    with open(os.path.join(calib, "extrinsics", "calib_chain.yaml")) as f:
        chain = f.read()
    T_cam_vlp16, T_vlp16_livox = rigid_matrix(chain, f"T_{cfg.camera}_vlp16"), rigid_matrix(chain, "T_vlp16_livox")
    T_cam_livox = rigid_matrix(chain, f"T_{cfg.camera}_livox")
    gap = np.linalg.inv(T_cam_livox) @ T_cam_vlp16 @ T_vlp16_livox
    angle = np.degrees(np.arccos(np.clip((np.trace(gap[:3, :3]) - 1) / 2, -1, 1)))
    print(f"calibration chain: camera-livox directly against camera-vlp16-livox differs by {angle:.3f} deg and "
          f"{1000 * np.linalg.norm(gap[:3, 3]):.1f} mm", flush=True)
    for sequence in sequences:
        spec, t0 = cfg.sequences[sequence], time.time()
        out = os.path.join(a.out_root, name, sequence)
        os.makedirs(os.path.join(out, "images"), exist_ok=True)
        traj = reference_trajectory(os.path.join(poses, "GT_pose_qnew", f"gt_{sequence}_qnew.bag"), cfg.pose_topic)
        # 2. the bag, checked against the checksum of the data record
        bag = os.path.join(a.raw_root, f"{sequence}.bag")
        download_in_ranges(spec["bag_url"], bag, spec["bag_bytes"], cfg.connections)
        print(f"{sequence}: downloaded in {time.time() - t0:.0f} s", flush=True)
        assert md5_of(bag) == spec["bag_md5"], f"{bag}: checksum differs from the data record"
        topics = bag_topics(bag)
        print(json.dumps(topics, indent=1), flush=True)
        wanted = {cfg.image_topic, *cfg.lidar_topics.values()}
        assert wanted <= set(topics), f"missing topics {sorted(wanted - set(topics))}"
        # 3. images at the wanted spacing, LiDAR points in their sensor frame
        lidar_of = {topic: lidar for lidar, topic in cfg.lidar_topics.items()}
        xyz_parts, time_parts = {k: [] for k in lidar_of.values()}, {k: [] for k in lidar_of.values()}
        span = {k: [np.inf, -np.inf] for k in lidar_of.values()}
        image_names, image_times, last, n_images, encodings = [], [], None, 0, set()
        with open(bag, "rb") as f:
            for m in read_messages(f, wanted):
                if m.topic == cfg.image_topic:
                    n_images += 1
                    stamp, img, encoding = IMAGE_DECODERS[m.type](m.data)
                    encodings.add(encoding)
                    assert img.shape[:2] == hw, (img.shape, hw)
                    if not traj.covers(np.array([stamp]))[0]:
                        continue
                    pos = traj.at(stamp)[1][0]
                    if last is not None and np.linalg.norm(pos - last) < cfg.frame_spacing_m:
                        continue
                    last = pos
                    image_names.append(f"{sequence}_{stamp:.3f}")
                    image_times.append(stamp)
                    Image.fromarray(img).save(os.path.join(out, "images", f"{image_names[-1]}.png"), compress_level=1)
                else:
                    lidar = lidar_of[m.topic]
                    xyz, t = LIDAR_TYPES[m.type](m.data)
                    stamp = np.frombuffer(m.data, "<u4", 2, 4)
                    rel = t - (stamp[0] + stamp[1] * 1e-9)
                    span[lidar] = [min(span[lidar][0], float(rel.min())), max(span[lidar][1], float(rel.max()))]
                    ok = np.isfinite(xyz).all(1) & (np.abs(xyz).max(1) > 1e-3) & traj.covers(t)
                    ok &= np.degrees(np.abs(np.arctan2(xyz[:, 1], xyz[:, 0]))) <= cfg.max_azimuth_deg
                    xyz_parts[lidar].append(xyz[ok])
                    time_parts[lidar].append(t[ok])
        order = np.argsort(image_times, kind="stable")
        assert len(order), f"{sequence}: no image lies on the reference trajectory"
        counts = {}
        for lidar in xyz_parts:
            t = np.concatenate(time_parts[lidar])
            idx = np.argsort(t, kind="stable")
            np.save(os.path.join(out, POINTS_FILE.format(lidar=lidar)), np.concatenate(xyz_parts[lidar])[idx])
            np.save(os.path.join(out, TIMES_FILE.format(lidar=lidar)), (t[idx] - traj.times[0]).astype(np.float32))
            counts[lidar] = {"scans": len(time_parts[lidar]), "points": int(len(t)), "point_time_minus_stamp_s": span[lidar]}
        np.savez(os.path.join(out, "poses.npz"), times=traj.times, positions=traj.positions, quats=traj.quats)
        info = {"sequence": sequence, "time_origin": float(traj.times[0]), "camera_params": params.tolist(), "camera_hw": list(hw),
                "T_camera_body": T_cam_vlp16.tolist(),
                "T_body_lidar": {"vlp16": np.eye(4).tolist(), "livox": T_vlp16_livox.tolist()},
                "image_names": [image_names[i] for i in order], "image_times": [image_times[i] for i in order],
                "images_in_bag": n_images, "image_encodings": sorted(encodings), "lidar": counts,
                "meta": run_metadata(a.config, dataclasses.asdict(cfg), seed=None)}
        with open(os.path.join(out, SEQUENCE_FILE), "w") as f:
            json.dump(info, f, indent=1)
        os.remove(bag)
        print(json.dumps({"sequence": sequence, "images_kept": len(order), "images_in_bag": n_images, "encodings": sorted(encodings),
                          "lidar": counts, "seconds": round(time.time() - t0)}, indent=1), flush=True)


if __name__ == "__main__":
    main()

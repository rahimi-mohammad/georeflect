from __future__ import annotations

import bz2
import dataclasses
import io
import math
import struct

import numpy as np
import pytest
import torch

from georeflect.data.botanicgarden import (BotanicParams, camera_params, read_opencv_yaml_numbers, rigid_matrix, scene_frames,
                                           spaced_frames)
from georeflect.data.cameras import CAMERA_MODELS
from georeflect.data.lidar_depth import (LidarDepthConfig, Trajectory, drop_disagreement, drop_edges, drop_occluded,
                                         drop_unsupported, fill_small_holes, lidar_depth, nearest_depth, points_to_world,
                                         quats_to_rots)
from georeflect.data.rosbag1 import (MAGIC, cloud_points, decode_image, decode_livox_custom, decode_point_cloud2, decode_pose_stamped,
                                     read_messages)

CFG = LidarDepthConfig(min_range_m=0.5, max_range_m=60.0, occlusion_window_px=5, occlusion_rel_gap=0.1, occlusion_min_count=2,
                       support_window_px=3, support_rel_tol=0.05, support_min_count=2, fill_window_px=5, fill_rel_spread=0.05,
                       fill_min_count=5, fill_passes=1, edge_window_px=3, edge_max_rel_spread=0.1)


# New - 2026-11-30
def _record(header: dict, data: bytes) -> bytes:
    h = b"".join(struct.pack("<I", len(k) + 1 + len(v)) + k.encode() + b"=" + v for k, v in header.items())
    return struct.pack("<I", len(h)) + h + struct.pack("<I", len(data)) + data


def _connection(conn: int, topic: str, kind: str) -> bytes:
    fields = b"".join(struct.pack("<I", len(x)) + x for x in (b"topic=" + topic.encode(), b"type=" + kind.encode()))
    return _record({"op": b"\x07", "conn": struct.pack("<I", conn), "topic": topic.encode()}, fields)


def _message(conn: int, data: bytes) -> bytes:
    return _record({"op": b"\x02", "conn": struct.pack("<I", conn), "time": struct.pack("<II", 1, 0)}, data)


def _ros_header(secs: int, nsecs: int, frame: bytes = b"f") -> bytes:
    return struct.pack("<IIII", 0, secs, nsecs, len(frame)) + frame


def test_bag_reader_decodes_the_four_message_types():
    pose = _ros_header(10, 500_000_000) + struct.pack("<7d", 1, 2, 3, 0, 0, 0, 1)
    img = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    image = _ros_header(11, 0) + struct.pack("<II", 2, 3) + struct.pack("<I", 4) + b"bgr8" + struct.pack("<BII", 0, 9, 18) + img.tobytes()
    livox = _ros_header(12, 0) + struct.pack("<QIB3x", 12_000_000_000, 1, 0) + struct.pack("<I", 1) + struct.pack("<IfffBBB", 250_000_000, 1, 2, 3, 0, 0, 0)
    names = [(b"x", 0, 7), (b"y", 4, 7), (b"z", 8, 7), (b"time", 12, 7)]
    cloud = _ros_header(13, 0) + struct.pack("<III", 1, 1, 4)
    cloud += b"".join(struct.pack("<I", len(n)) + n + struct.pack("<IBI", off, kind, 1) for n, off, kind in names)
    cloud += struct.pack("<BIII", 0, 16, 16, 16) + struct.pack("<ffff", 4, 5, 6, 0.05) + b"\x01"
    inner = (_connection(0, "/pose", "geometry_msgs/PoseStamped") + _connection(1, "/img", "sensor_msgs/Image")
             + _connection(2, "/livox", "livox_ros_driver/CustomMsg") + _connection(3, "/cloud", "sensor_msgs/PointCloud2")
             + _message(0, pose) + _message(1, image) + _message(2, livox) + _message(3, cloud))
    chunk = lambda name, payload: _record({"op": b"\x05", "compression": name, "size": struct.pack("<I", len(inner))}, payload)  # noqa: E731
    whole = MAGIC + chunk(b"none", inner) + chunk(b"bz2", bz2.compress(inner))
    msgs = list(read_messages(io.BytesIO(whole), {"/pose", "/img", "/livox", "/cloud"}))
    assert [m.topic for m in msgs] == ["/pose", "/img", "/livox", "/cloud"] * 2
    # a file cut inside the last chunk still gives the complete part
    assert len(list(read_messages(io.BytesIO(whole[:-5]), {"/pose"}))) == 1
    t, p, q = decode_pose_stamped(msgs[0].data)
    assert t == 10.5 and p.tolist() == [1, 2, 3] and q.tolist() == [0, 0, 0, 1]
    t, out, enc = decode_image(msgs[1].data)
    assert t == 11 and enc == "bgr8" and np.array_equal(out, img[..., ::-1])
    _, xyz, times = decode_livox_custom(msgs[2].data)
    assert xyz.tolist() == [[1, 2, 3]] and times[0] == pytest.approx(12.25)
    xyz, times = cloud_points(*decode_point_cloud2(msgs[3].data)[::-1])
    assert xyz.tolist() == [[4, 5, 6]] and times[0] == pytest.approx(13.05)


def _turning_trajectory() -> Trajectory:
    # 90 deg/s about z while moving along x at 1 m/s; every second quaternion has its sign flipped
    t = np.linspace(0, 1, 11)
    half = np.radians(90 * t) / 2
    q = np.stack([0 * t, 0 * t, np.sin(half), np.cos(half)], -1) * np.where(np.arange(11) % 2, -1, 1)[:, None]
    return Trajectory(t, np.stack([t, 0 * t, 0 * t], -1), q)


def test_trajectory_interpolates_rotation_and_position():
    traj = _turning_trajectory()
    R, p = traj.at(np.array([0.0, 0.25, 0.333, 1.0]))
    for k, t in enumerate([0.0, 0.25, 0.333, 1.0]):
        a = math.radians(90 * t)
        assert np.allclose(R[k], [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]], atol=1e-9)
        assert np.allclose(p[k], [t, 0, 0])
    assert traj.rotation_rate_deg_s(np.array([0.5]), 0.1)[0] == pytest.approx(90, abs=1e-6)
    with pytest.raises(AssertionError):
        traj.at(np.array([1.1]))


def test_points_of_a_moving_lidar_land_on_the_static_point():
    traj = _turning_trajectory()
    T_body_lidar = np.eye(4)
    T_body_lidar[:3, 3] = [0.1, -0.2, 0.3]
    t = np.linspace(0.05, 0.95, 7)
    R, p = traj.at(t)
    world = np.array([2.0, 3.0, 0.5])
    lidar = np.einsum("nji,nj->ni", R, world - p) - T_body_lidar[:3, 3]
    out = points_to_world(lidar.astype(np.float32), t, traj, T_body_lidar, points_per_chunk=3)
    assert out.dtype == np.float32 and np.allclose(out, world, atol=1e-5)


def test_nearest_depth_keeps_the_front_point_of_a_pixel():
    K = np.array([[10.0, 0, 4.0], [0, 10.0, 3.0], [0, 0, 1.0]])
    X = np.array([[0, 0, 5.0], [0, 0, 3.0], [0, 0, 0.1], [0, 0, -2.0], [100.0, 0, 3.0], [0, 0, 80.0]])
    D = nearest_depth(X, K, (7, 9), CFG)
    assert D[3, 4] == 3.0 and (D > 0).sum() == 1 and D.dtype == np.float32


def test_occluded_unsupported_and_empty_pixels():
    D = np.full((9, 9), 5.0, np.float32)
    D[:, 4] = 2.0
    out = drop_occluded(D, CFG)
    assert (out[:, 4] == 2.0).all() and (out[2:-2, [2, 3, 5, 6]] == 0).all() and (out[:, [0, 1, 7, 8]] == 5.0).all()
    lone = np.zeros((9, 9), np.float32)
    lone[4, 4] = 3.0
    lone[0:2, 0:2] = 4.0
    kept = drop_unsupported(lone, CFG)
    assert kept[4, 4] == 0 and (kept[0:2, 0:2] == 4.0).all()
    hole = np.full((9, 9), 4.0, np.float32)
    hole[4, 4] = 0
    assert fill_small_holes(hole, CFG)[4, 4] == pytest.approx(4.0)
    hole[4, 5:] = 8.0
    assert fill_small_holes(hole, CFG)[4, 4] == 0


def test_depth_edges_are_dropped_unless_the_window_is_one_pixel():
    D = np.full((6, 8), 4.0, np.float32)
    D[:, 4:] = 8.0
    D[0, 0] = 0
    out = drop_edges(D, CFG)
    assert (out[:, [3, 4]] == 0).all() and (out[1:, :3] == 4.0).all() and (out[:, 5:] == 8.0).all() and out[0, 0] == 0
    assert np.array_equal(drop_edges(D, dataclasses.replace(CFG, edge_window_px=1)), D)


def test_pixels_on_which_two_lidars_disagree_are_dropped():
    D = np.full((2, 3), 5.0, np.float32)
    a, b = D.copy(), D.copy()
    a[0, 0], b[0, 1], b[1, 2] = 6.0, 5.1, 0
    out = drop_disagreement(D, [a, b], 0.05)
    assert out[0, 0] == 0 and (out > 0).sum() == 5


def test_lidar_depth_of_a_wall_is_dense_and_exact():
    K = np.array([[40.0, 0, 31.5], [0, 40.0, 23.5], [0, 0, 1.0]])
    rng = np.random.default_rng(0)
    xy = rng.uniform(-6, 6, (40000, 2))
    D, stats = lidar_depth(np.column_stack([xy, np.full(len(xy), 8.0)]), K, (48, 64), CFG)
    assert np.allclose(D[D > 0], 8.0) and stats["valid_frac"] > 0.95
    assert stats["hit_frac"] >= stats["visible_frac"] >= stats["supported_frac"] > 0 and stats["filled_frac"] >= stats["valid_frac"]


YAML = """%YAML:1.0
image_width: 960
image_height: 600
distortion_parameters:
   k1: -0.06
   k2: 9.4e-02
   p1: 0.0
   p2: 0.0
projection_parameters:
   fx: 642.9
   fy: 641.9
   cx: 460.2
   cy: 308.6
T_rgb0_vlp16: !!opencv-matrix
   rows: 4
   cols: 4
   dt: d
   data: [0.0,-1.0,0.0,0.1,
          0.0,0.0,-1.0,-0.2,
          1.0,0.0,0.0,0.3,
          0.0,0.0,0.0,1.0]
"""


def test_calibration_files_are_read():
    params, hw = camera_params(YAML)
    assert hw == (600, 960) and np.allclose(params, [642.9, 641.9, 460.7, 309.1, -0.06, 0.094, 0, 0])
    T = rigid_matrix(YAML, "T_rgb0_vlp16")
    assert np.allclose(T @ [5.0, 0, 0, 1], [0.1, -0.2, 5.3, 1])
    with pytest.raises(AssertionError):
        read_opencv_yaml_numbers(YAML, "T_rgb0_livox")


def test_opencv_distortion_formula():
    xy = torch.tensor([[0.3, -0.2]], dtype=torch.float64)
    k1, k2, p1, p2 = -0.06, 0.094, 0.001, -0.002
    d = CAMERA_MODELS["OPENCV"].distort(xy, torch.tensor([k1, k2, p1, p2], dtype=torch.float64))
    x, y, r2 = 0.3, -0.2, 0.13
    f = 1 + k1 * r2 + k2 * r2 ** 2
    assert torch.allclose(d, torch.tensor([[x * f + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                                            y * f + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y]], dtype=torch.float64))


def test_frames_are_spaced_slow_and_split_into_parts():
    t = np.linspace(0, 10, 101)
    traj = Trajectory(t, np.stack([t, 0 * t, 0 * t], -1), np.tile([0.0, 0, 0, 1], (101, 1)))
    times = np.linspace(0, 10, 1001)
    sel = spaced_frames(times, traj, 0.5)
    assert len(sel) == 20 or len(sel) == 21
    assert np.all(np.diff(times[sel]) >= 0.5 - 1e-9)
    p = BotanicParams.from_dict({"frames_per_scene": 5, "frame_spacing_m": 0.5, "max_rotation_rate_deg_s": 15.0,
                                 "rotation_rate_half_window_s": 0.1, "lidars": ["livox"], "lidar_half_window_s": 1.0,
                                 "time_offsets_s": {"camera": 0.0, "livox": 0.0}, "cross_lidar_rel_tol": 0.05,
                                 "lidar_depth": CFG.__dict__})
    info = {"image_times": times.tolist()}
    first, second = scene_frames(info, traj, p, "seq__part_0"), scene_frames(info, traj, p, "seq__part_1")
    assert len(first) == len(second) == 5 and second[0] > first[-1]
    with pytest.raises(AssertionError):
        scene_frames(info, traj, p, "seq__part_9")


def test_quaternions_to_rotations():
    R = quats_to_rots(np.array([[0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)]]))[0]
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])

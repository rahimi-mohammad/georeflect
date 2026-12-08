from __future__ import annotations

import bz2
import io
import struct
from dataclasses import dataclass
from typing import BinaryIO, Callable, Collection, Dict, Iterator, List, Tuple

import numpy as np

from georeflect.registry import Registry

MAGIC = b"#ROSBAG V2.0\n"
OP_MESSAGE, OP_CHUNK, OP_CONNECTION = 0x02, 0x05, 0x07
POINT_FIELD_TYPES = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 8: "<f8"}
LIVOX_POINT = np.dtype([("offset_time", "<u4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("reflectivity", "u1"),
                        ("tag", "u1"), ("line", "u1")])


def _lz4(data: bytes) -> bytes:
    import lz4.frame
    return lz4.frame.decompress(data)


CHUNK_COMPRESSION: Registry[Callable[[bytes], bytes]] = Registry("bag chunk compression")
CHUNK_COMPRESSION.register("none")(lambda b: b)
CHUNK_COMPRESSION.register("bz2")(bz2.decompress)
CHUNK_COMPRESSION.register("lz4")(_lz4)


# New - 2026-11-30
@dataclass(frozen=True)
class BagMessage:
    topic: str
    type: str
    data: bytes


def _fields(block: bytes) -> Dict[str, bytes]:
    out, i = {}, 0
    while i < len(block):
        n, = struct.unpack_from("<I", block, i)
        name, value = block[i + 4:i + 4 + n].split(b"=", 1)
        out[name.decode()] = value
        i += 4 + n
    return out


def _records(f: BinaryIO) -> Iterator[Tuple[Dict[str, bytes], bytes]]:
    # stops silently at a record cut short by an incomplete file
    while True:
        head = f.read(4)
        if len(head) < 4:
            return
        block = f.read(struct.unpack("<I", head)[0])
        size = f.read(4)
        if len(size) < 4:
            return
        n, = struct.unpack("<I", size)
        data = f.read(n)
        if len(data) < n:
            return
        yield _fields(block), data


def read_messages(f: BinaryIO, topics: Collection[str]) -> Iterator[BagMessage]:
    """Messages of the topics in file order, without the bag's index."""
    assert f.read(len(MAGIC)) == MAGIC, "not a ROS 1 bag (version 2.0)"
    connections: Dict[int, Tuple[str, str]] = {}

    def walk(g: BinaryIO) -> Iterator[BagMessage]:
        for head, data in _records(g):
            op = head["op"][0]
            if op == OP_CHUNK:
                yield from walk(io.BytesIO(CHUNK_COMPRESSION[head["compression"].decode()](data)))
            elif op == OP_CONNECTION:
                connections[struct.unpack("<I", head["conn"])[0]] = (head["topic"].decode(), _fields(data)["type"].decode())
            elif op == OP_MESSAGE:
                topic, kind = connections[struct.unpack("<I", head["conn"])[0]]
                if topic in topics:
                    yield BagMessage(topic, kind, data)

    yield from walk(f)


def bag_topics(path: str) -> Dict[str, str]:
    """Topic -> message type, from the connection records in the index at the end of a complete bag."""
    with open(path, "rb") as f:
        assert f.read(len(MAGIC)) == MAGIC, "not a ROS 1 bag (version 2.0)"
        head, _ = next(_records(f))
        f.seek(struct.unpack("<Q", head["index_pos"])[0])
        return {h["topic"].decode(): _fields(d)["type"].decode() for h, d in _records(f) if h["op"][0] == OP_CONNECTION}


def _header(d: bytes) -> Tuple[float, int]:
    _, secs, nsecs, n = struct.unpack_from("<IIII", d, 0)
    return secs + nsecs * 1e-9, 16 + n


def _string(d: bytes, i: int) -> Tuple[str, int]:
    n, = struct.unpack_from("<I", d, i)
    return d[i + 4:i + 4 + n].decode(), i + 4 + n


def _bayer(code: str) -> Callable[[np.ndarray], np.ndarray]:
    def convert(raw: np.ndarray) -> np.ndarray:
        import cv2
        return cv2.cvtColor(raw[..., 0], getattr(cv2, code))
    return convert


IMAGE_ENCODINGS: Registry[Callable[[np.ndarray], np.ndarray]] = Registry("image encoding")
IMAGE_ENCODINGS.register("rgb8")(lambda raw: raw)
IMAGE_ENCODINGS.register("bgr8")(lambda raw: raw[..., ::-1])
IMAGE_ENCODINGS.register("mono8")(lambda raw: np.repeat(raw, 3, axis=-1))
# OpenCV names a Bayer pattern by its second row, so ROS rggb is OpenCV BG
IMAGE_ENCODINGS.register("bayer_rggb8")(_bayer("COLOR_BayerBG2RGB"))
IMAGE_ENCODINGS.register("bayer_bggr8")(_bayer("COLOR_BayerRG2RGB"))
IMAGE_ENCODINGS.register("bayer_gbrg8")(_bayer("COLOR_BayerGR2RGB"))
IMAGE_ENCODINGS.register("bayer_grbg8")(_bayer("COLOR_BayerGB2RGB"))


def decode_image(d: bytes) -> Tuple[float, np.ndarray, str]:
    stamp, i = _header(d)
    h, w = struct.unpack_from("<II", d, i)
    encoding, i = _string(d, i + 8)
    _, step, size = struct.unpack_from("<BII", d, i)
    raw = np.frombuffer(d, np.uint8, size, i + 9).reshape(h, step)
    channels = step // w
    img = IMAGE_ENCODINGS[encoding](raw[:, :w * channels].reshape(h, w, channels))
    assert img.shape == (h, w, 3) and img.dtype == np.uint8, (encoding, img.shape)
    return stamp, np.ascontiguousarray(img), encoding


def decode_compressed_image(d: bytes) -> Tuple[float, np.ndarray, str]:
    from PIL import Image
    stamp, i = _header(d)
    encoding, i = _string(d, i)
    size, = struct.unpack_from("<I", d, i)
    return stamp, np.asarray(Image.open(io.BytesIO(d[i + 4:i + 4 + size])).convert("RGB")), encoding


IMAGE_DECODERS: Registry[Callable[[bytes], Tuple[float, np.ndarray, str]]] = Registry("image message")
IMAGE_DECODERS.register("sensor_msgs/Image")(decode_image)
IMAGE_DECODERS.register("sensor_msgs/CompressedImage")(decode_compressed_image)


def decode_point_cloud2(d: bytes) -> Tuple[float, np.ndarray]:
    stamp, i = _header(d)
    h, w, n_fields = struct.unpack_from("<III", d, i)
    i += 12
    names, formats, offsets = [], [], []
    for _ in range(n_fields):
        name, i = _string(d, i)
        offset, kind, count = struct.unpack_from("<IBI", d, i)
        i += 9
        assert count == 1, (name, count)
        names.append(name), formats.append(POINT_FIELD_TYPES[kind]), offsets.append(offset)
    big_endian, point_step, _, size = struct.unpack_from("<BIII", d, i)
    assert not big_endian and size == h * w * point_step, (big_endian, size, h, w, point_step)
    dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": point_step})
    return stamp, np.frombuffer(d, dtype, h * w, i + 13)


def cloud_points(cloud: np.ndarray, stamp: float) -> Tuple[np.ndarray, np.ndarray]:
    # xyz (N, 3) float32 and the absolute time of every point (N,) float64
    xyz = np.stack([cloud["x"], cloud["y"], cloud["z"]], -1).astype(np.float32)
    assert "time" in cloud.dtype.names, f"point cloud without per-point time: {cloud.dtype.names}"
    return xyz, stamp + cloud["time"].astype(np.float64)


def decode_livox_custom(d: bytes) -> Tuple[float, np.ndarray, np.ndarray]:
    stamp, i = _header(d)
    timebase_ns, n, _ = struct.unpack_from("<QIB", d, i)
    i += 8 + 4 + 1 + 3
    size, = struct.unpack_from("<I", d, i)
    assert size == n, (size, n)
    p = np.frombuffer(d, LIVOX_POINT, n, i + 4)
    xyz = np.stack([p["x"], p["y"], p["z"]], -1).astype(np.float32)
    return stamp, xyz, (timebase_ns + p["offset_time"].astype(np.float64)) * 1e-9


def decode_pose_stamped(d: bytes) -> Tuple[float, np.ndarray, np.ndarray]:
    # position (3,) and quaternion (x, y, z, w)
    stamp, i = _header(d)
    v = np.frombuffer(d, "<f8", 7, i)
    return stamp, v[:3].copy(), v[3:].copy()


def read_poses(path: str, topic: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: List[Tuple[float, np.ndarray, np.ndarray]] = []
    with open(path, "rb") as f:
        for m in read_messages(f, {topic}):
            assert m.type == "geometry_msgs/PoseStamped", m.type
            rows.append(decode_pose_stamped(m.data))
    assert rows, f"no '{topic}' messages in {path}"
    rows.sort(key=lambda r: r[0])
    return np.array([r[0] for r in rows]), np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows])

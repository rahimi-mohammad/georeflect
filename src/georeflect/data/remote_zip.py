from __future__ import annotations

import functools
import io
import os
import struct
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Sequence

import requests

from georeflect.data.datasets import USER_AGENT

LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")
LOCAL_SIGNATURE = 0x04034B50


# New - 2026-12-04
def get_range(session: requests.Session, url: str, start: int, length: int, timeout: float, retries: int) -> bytes:
    assert start >= 0 and length > 0, (start, length)
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, headers={"Range": f"bytes={start}-{start + length - 1}"}, timeout=timeout)
            r.raise_for_status()
            assert r.status_code == 206, f"the server ignored the byte range (status {r.status_code})"
            assert len(r.content) == length, f"got {len(r.content)} bytes of {length}"
            return r.content
        except (requests.exceptions.RequestException, AssertionError) as e:
            if attempt == retries:
                raise RuntimeError(f"bytes {start}+{length} of {url} failed {retries} times: {e}") from e
            time.sleep(5 * attempt)
    raise AssertionError("unreachable")


class HttpRangeFile(io.RawIOBase):
    def __init__(self, session: requests.Session, url: str, size: int, timeout: float, retries: int = 5):
        assert size > 0, size
        self.session, self.url, self.size, self.timeout, self.retries = session, url, size, timeout, retries
        self.pos = 0
        self.requests_made = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        assert 0 <= self.pos <= self.size, (self.pos, self.size)
        return self.pos

    def readinto(self, buffer) -> int:
        n = min(self.size, self.pos + len(buffer)) - self.pos
        if n <= 0:
            return 0
        data = get_range(self.session, self.url, self.pos, n, self.timeout, self.retries)
        self.requests_made += 1
        buffer[:n] = data
        self.pos += n
        return n


def new_session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def remote_size(session: requests.Session, url: str, timeout: float) -> int:
    head = session.head(url, timeout=timeout, allow_redirects=True)
    head.raise_for_status()
    size = int(head.headers.get("Content-Length", 0))
    assert size > 0 and head.headers.get("Accept-Ranges") == "bytes", f"{url}: no size or no byte ranges"
    return size


@functools.lru_cache(maxsize=16)
def remote_members(url: str, timeout: float = 120.0) -> Dict[str, zipfile.ZipInfo]:
    session = new_session()
    raw = HttpRangeFile(session, url, remote_size(session, url, timeout), timeout)
    with zipfile.ZipFile(io.BufferedReader(raw, buffer_size=1 << 16)) as zf:
        return {i.filename: i for i in zf.infolist() if not i.is_dir()}


def read_member(session: requests.Session, url: str, info: zipfile.ZipInfo, timeout: float, retries: int) -> bytes:
    assert info.compress_type == zipfile.ZIP_STORED, f"{info.filename}: only stored (uncompressed) members can be read by range"
    head = LOCAL_HEADER.unpack(get_range(session, url, info.header_offset, LOCAL_HEADER.size, timeout, retries))
    assert head[0] == LOCAL_SIGNATURE, f"{info.filename}: no local header at {info.header_offset}"
    start = info.header_offset + LOCAL_HEADER.size + head[9] + head[10]
    data = get_range(session, url, start, info.compress_size, timeout, retries) if info.compress_size else b""
    assert zlib.crc32(data) & 0xFFFFFFFF == info.CRC, f"{info.filename}: CRC mismatch"
    return data


def fetch_members(url: str, names: Sequence[str], dst_root: str, workers: int = 16, timeout: float = 120.0,
                  retries: int = 5) -> int:
    # members are written to <dst_root>/<member path>; complete files are kept, so a rerun resumes
    infos = remote_members(url)
    missing = [n for n in names if n not in infos]
    assert not missing, f"{url}: {len(missing)} of {len(names)} members missing, e.g. {missing[:3]}"
    local = threading.local()

    def one(name: str) -> int:
        assert not os.path.isabs(name) and ".." not in name.split("/"), f"unsafe member path {name}"
        dst = os.path.join(dst_root, name)
        if os.path.exists(dst) and os.path.getsize(dst) == infos[name].file_size:
            return 0
        if not hasattr(local, "session"):
            local.session = new_session()
        data = read_member(local.session, url, infos[name], timeout, retries)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst + ".part", "wb") as f:
            f.write(data)
        os.replace(dst + ".part", dst)
        return len(data)

    with ThreadPoolExecutor(workers) as pool:
        return sum(pool.map(one, names))

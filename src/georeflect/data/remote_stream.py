from __future__ import annotations

import collections
import hashlib
import io
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, Deque

import requests

from georeflect.data.remote_zip import get_range, new_session


# New - 2026-12-05: some servers refuse HEAD, a one-byte range request still reports the total size
def range_total_size(url: str, timeout: float, retries: int) -> int:
    session = new_session()
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, headers={"Range": "bytes=0-0"}, timeout=timeout)
            r.raise_for_status()
            m = re.fullmatch(r"bytes 0-0/(\d+)", r.headers.get("Content-Range", ""))
            assert r.status_code == 206 and m, f"no byte ranges (status {r.status_code}, Content-Range {r.headers.get('Content-Range')})"
            return int(m.group(1))
        except (requests.exceptions.RequestException, AssertionError) as e:
            if attempt == retries:
                raise RuntimeError(f"{url}: size unknown after {retries} attempts: {e}") from e
            time.sleep(5 * attempt)
    raise AssertionError("unreachable")


def http_range_fetcher(url: str, timeout: float, retries: int) -> Callable[[int, int], bytes]:
    local = threading.local()

    def fetch(start: int, length: int) -> bytes:
        if not hasattr(local, "session"):
            local.session = new_session()
        return get_range(local.session, url, start, length, timeout, retries)

    return fetch


# New - 2026-12-05: sequential reads with `connections` chunk requests in flight; the md5 covers each byte once
class PrefetchReader(io.RawIOBase):
    def __init__(self, fetch: Callable[[int, int], bytes], size: int, chunk_bytes: int, connections: int):
        assert size > 0 and chunk_bytes > 0 and connections > 0, (size, chunk_bytes, connections)
        self.fetch, self.size, self.chunk_bytes, self.connections = fetch, size, chunk_bytes, connections
        self.pool = ThreadPoolExecutor(connections)
        self.ahead: Deque[Future] = collections.deque()
        self.next_start, self.pos = 0, 0
        self.buf = memoryview(b"")
        self.md5 = hashlib.md5(usedforsecurity=False)
        for _ in range(connections):
            self._request()

    def _request(self) -> None:
        if self.next_start < self.size:
            n = min(self.chunk_bytes, self.size - self.next_start)
            self.ahead.append(self.pool.submit(self.fetch, self.next_start, n))
            self.next_start += n

    def _take(self) -> None:
        chunk = self.ahead.popleft().result()
        self.md5.update(chunk)
        self.buf = memoryview(chunk)
        self._request()

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def readinto(self, b) -> int:
        if not len(self.buf):
            if not self.ahead:
                return 0
            self._take()
        n = min(len(b), len(self.buf))
        b[:n] = self.buf[:n]
        self.buf, self.pos = self.buf[n:], self.pos + n
        return n

    def drain(self) -> str:
        while self.ahead:
            self._take()
        self.buf, self.pos = memoryview(b""), self.size
        return self.md5.hexdigest()

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        super().close()

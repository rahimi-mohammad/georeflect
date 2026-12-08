from __future__ import annotations

import argparse
import os
import re
import shutil
import zipfile

from georeflect.data.usegeo import NEEDED_MEMBERS


# New - 2026-12-02: copies only the files the reader needs out of the published archives Dataset-<n>.zip
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--archives", nargs="+", required=True)
    p.add_argument("--out-root", required=True, help="Dataset-<n> folders are written here")
    a = p.parse_args()
    wanted = [re.compile(r) for r in NEEDED_MEMBERS]
    root = os.path.realpath(a.out_root)
    for archive in a.archives:
        n_new = n_kept = size = 0
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if info.is_dir() or not any(r.fullmatch(info.filename) for r in wanted):
                    continue
                dst = os.path.realpath(os.path.join(root, info.filename))
                assert dst.startswith(root + os.sep), f"{archive}: member {info.filename!r} leaves {root}"
                size += info.file_size
                if os.path.exists(dst) and os.path.getsize(dst) == info.file_size:
                    n_kept += 1
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with z.open(info) as src, open(dst + ".part", "wb") as out:
                    shutil.copyfileobj(src, out, length=1 << 22)
                os.replace(dst + ".part", dst)
                n_new += 1
        print(f"{os.path.basename(archive)}: {n_new} files written, {n_kept} already there, {size / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()

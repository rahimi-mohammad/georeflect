from __future__ import annotations

import os
import sys

import pytest

# New - 2026-11-10
if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", os.path.join(root, "tests"), *sys.argv[1:]]))

from __future__ import annotations

import argparse

from georeflect.backbones.base import BackboneConfig


# New - 2026-11-09
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    cfg = BackboneConfig.from_json(a.config)
    from huggingface_hub import snapshot_download
    # from_pretrained reads config.json and model.safetensors; skip the duplicate model.pt
    print(snapshot_download(cfg.checkpoint, allow_patterns=["config.json", "*.safetensors"]), flush=True)


if __name__ == "__main__":
    main()

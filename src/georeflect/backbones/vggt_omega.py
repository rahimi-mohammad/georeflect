from __future__ import annotations

import contextlib
import json
from dataclasses import asdict, dataclass
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from georeflect.backbones.base import BACKBONES, BackboneOutput
from georeflect.backbones.vggt import PRECISIONS, extrinsic_to_T, vggt_K_to_centre
from georeflect.data.locate import find_files
from georeflect.registry import Registry


# New - 2026-11-25
@dataclass(frozen=True)
class OmegaCheckpoint:
    file: str
    image_resolution: int
    patch_size: int


OMEGA_CHECKPOINTS: Registry[OmegaCheckpoint] = Registry("VGGT-Omega checkpoint")
# the model card asks for image_resolution 416 with the benchmark checkpoint and 512 with the in-the-wild one
OMEGA_CHECKPOINTS.register("vggt_omega_1b_416_reproduce")(OmegaCheckpoint("vggt_omega_1b_416_reproduce.pt", 416, 16))
OMEGA_CHECKPOINTS.register("vggt_omega_1b_512")(OmegaCheckpoint("vggt_omega_1b_512.pt", 512, 16))


def balanced_input_hw(H: int, W: int, image_resolution: int, patch_size: int) -> Tuple[int, int]:
    # VGGT-Omega's 'balanced' resize: about (image_resolution / patch_size)^2 patches, each side a whole number of patches
    assert image_resolution % patch_size == 0 and 0.5 <= H / W <= 2.0, (H, W, image_resolution, patch_size)
    tokens = (image_resolution // patch_size) ** 2
    w_patches = np.sqrt(tokens / (H / W))
    h_patches = tokens / w_patches
    return max(1, int(np.round(h_patches))) * patch_size, max(1, int(np.round(w_patches))) * patch_size


def rescale_K(K: Tensor, src_hw: Tuple[int, int], dst_hw: Tuple[int, int]) -> Tensor:
    # pixel-corner convention, as VGGT-Omega returns it: a coordinate scales with the image side
    assert K.shape[-2:] == (3, 3), K.shape
    K = K.clone()
    K[..., 0, :] *= dst_hw[1] / src_hw[1]
    K[..., 1, :] *= dst_hw[0] / src_hw[0]
    return K


def no_tracks(N: int) -> dict:
    return {"tracks_uv": np.zeros((0, N, 2), np.float32), "tracks_vis": np.zeros((0, N), np.float32),
            "tracks_conf": np.zeros((0, N), np.float32), "tracks_query_view": np.zeros((0,), np.int16)}


@BACKBONES.register("vggt_omega")
class VGGTOmegaBackbone:
    def __init__(self, checkpoint: str, precision: str, track_iters: int, device: str,
                 checkpoint_roots: Sequence[str] = ()):
        from vggt_omega.models import VGGTOmega
        assert track_iters == 0, "VGGT-Omega has no tracking head; set track_iters to 0"
        self.checkpoint, self.precision, self.track_iters, self.device = checkpoint, precision, track_iters, device
        self.spec, self.dtype = OMEGA_CHECKPOINTS[checkpoint], PRECISIONS[precision]
        files = find_files(list(checkpoint_roots), self.spec.file)
        assert len(files) == 1, f"need one '{self.spec.file}' under --checkpoint-roots {list(checkpoint_roots)}, found {files}"
        state = torch.load(files[0], map_location="cpu", weights_only=True)
        if isinstance(state, dict) and ("model" in state or "state_dict" in state):
            state = state.get("model", state.get("state_dict"))
        # autocast off: predict sets the aggregator precision itself, a T4 would otherwise get emulated bf16
        model = VGGTOmega(patch_size=self.spec.patch_size, autocast=False)
        model.load_state_dict(state, strict=True)
        self.model = model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        n_params = sum(p.numel() for p in self.model.parameters())
        print(json.dumps({"backbone": "vggt_omega", "checkpoint": checkpoint, **asdict(self.spec), "path": files[0],
                          "precision": precision, "device": device, "parameters": n_params}), flush=True)

    @torch.no_grad()
    def predict(self, images: np.ndarray, queries: List[np.ndarray]) -> BackboneOutput:
        from vggt_omega.utils.pose_enc import encoding_to_camera
        assert images.dtype == np.uint8 and images.ndim == 4 and images.shape[-1] == 3, (images.dtype, images.shape)
        N, H, W, _ = images.shape
        assert len(queries) == N and all(q.shape[0] == 0 for q in queries), "use the 'none' query sampler"
        h, w = balanced_input_hw(H, W, self.spec.image_resolution, self.spec.patch_size)
        # 1. resize to the model's input grid, 2. aggregator in the chosen precision, heads in fp32, 3. back to (H, W)
        x = torch.from_numpy(images).to(self.device).permute(0, 3, 1, 2).float().div_(255)
        x = F.interpolate(x, size=(h, w), mode="bicubic", align_corners=False, antialias=True).clamp_(0, 1)[None]
        device_type = torch.device(self.device).type
        reduced = self.dtype != torch.float32
        with torch.autocast(device_type=device_type, dtype=self.dtype) if reduced else contextlib.nullcontext():
            tokens, ps_idx = self.model.aggregator(x)
        with torch.autocast(device_type=device_type, enabled=False):
            pose_enc = self.model.camera_head(tokens, patch_token_start=ps_idx)
            depth, depth_conf = self.model.dense_head(tokens, images=x, patch_token_start=ps_idx)
        extri, intri = encoding_to_camera(pose_enc, (h, w))
        depth = depth[0, ..., 0] if depth.ndim == 5 else depth[0]
        assert depth.shape == (N, h, w) and depth_conf[0].shape == (N, h, w), (depth.shape, depth_conf.shape)
        back = lambda m: F.interpolate(m[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]  # noqa: E731
        K = vggt_K_to_centre(rescale_K(intri[0].float(), (h, w), (H, W)))
        return BackboneOutput(depth=back(depth.float()).cpu().numpy(), depth_conf=back(depth_conf[0].float()).cpu().numpy(),
                              T=extrinsic_to_T(extri[0].float()).cpu().numpy(), K=K.cpu().numpy(), **no_tracks(N))

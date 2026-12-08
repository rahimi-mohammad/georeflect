from __future__ import annotations

import json
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from georeflect.backbones.base import BACKBONES, BackboneOutput

PRECISIONS = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


# New - 2026-11-09
def track_from_every_view(tracker, fmaps: Tensor, queries: List[Tensor], iters: int
                          ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    # VGGT's tracker queries in frame 0 only: rotate the feature maps so view k comes first, then undo the order
    S = fmaps.shape[1]
    assert len(queries) == S
    uv, vis, conf, qv = [], [], [], []
    for k, q in enumerate(queries):
        if q.shape[0] == 0:
            continue
        order = [k] + [s for s in range(S) if s != k]
        inv = torch.argsort(torch.tensor(order, device=fmaps.device))
        coords, v, c = tracker(query_points=q[None], fmaps=fmaps[:, order], iters=iters)
        uv.append(coords[-1][0][inv].transpose(0, 1).float())
        vis.append(v[0][inv].transpose(0, 1).float())
        conf.append(c[0][inv].transpose(0, 1).float())
        qv.append(torch.full((q.shape[0],), k, dtype=torch.int16))
    return torch.cat(uv), torch.cat(vis), torch.cat(conf), torch.cat(qv)


def extrinsic_to_T(extri: Tensor) -> Tensor:
    bottom = torch.zeros(*extri.shape[:-2], 1, 4, dtype=extri.dtype, device=extri.device)
    bottom[..., 0, 3] = 1
    return torch.cat([extri, bottom], -2)


def vggt_K_to_centre(K: Tensor) -> Tensor:
    # VGGT puts the principal point at (W/2, H/2), the image centre with the origin at the image corner
    K = K.clone()
    K[..., 0, 2] -= 0.5
    K[..., 1, 2] -= 0.5
    return K


@BACKBONES.register("vggt")
class VGGTBackbone:
    # New - 2026-11-25: checkpoint_roots keeps the backbone signature uniform; VGGT-1B comes from the hub
    def __init__(self, checkpoint: str, precision: str, track_iters: int, device: str,
                 checkpoint_roots: Sequence[str] = ()):
        from vggt.models.vggt import VGGT
        self.checkpoint, self.precision, self.track_iters, self.device = checkpoint, precision, track_iters, device
        self.dtype = PRECISIONS[precision]
        self.model = VGGT.from_pretrained(checkpoint).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        n_params = sum(p.numel() for p in self.model.parameters())
        print(json.dumps({"backbone": "vggt", "checkpoint": checkpoint, "precision": precision,
                          "track_iters": track_iters, "device": device, "parameters": n_params}), flush=True)

    @torch.no_grad()
    def predict(self, images: np.ndarray, queries: List[np.ndarray]) -> BackboneOutput:
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        assert images.dtype == np.uint8 and images.ndim == 4 and images.shape[-1] == 3, (images.dtype, images.shape)
        N, H, W, _ = images.shape
        assert len(queries) == N and H % 14 == 0 and W % 14 == 0, (len(queries), H, W)
        x = torch.from_numpy(images).to(self.device).permute(0, 3, 1, 2).float().div_(255)[None]
        amp = dict(device_type=torch.device(self.device).type, dtype=self.dtype, enabled=self.dtype != torch.float32)
        # 1. shared tokens, 2. camera and depth heads in fp32 as in VGGT.forward, 3. tracks from every view
        with torch.autocast(**amp):
            tokens, ps_idx = self.model.aggregator(x)
        with torch.autocast(device_type=amp["device_type"], enabled=False):
            # New - 2026-11-10: the fp32 heads read only these token layers; cast them, leave the rest in fp16
            used = set(self.model.depth_head.intermediate_layer_idx) | {len(tokens) - 1}
            tokens32 = [t.float() if k in used else t for k, t in enumerate(tokens)]
            pose_enc = self.model.camera_head(tokens32)[-1]
            extri, intri = pose_encoding_to_extri_intri(pose_enc, (H, W))
            depth, depth_conf = self.model.depth_head(tokens32, images=x, patch_start_idx=ps_idx)
            del tokens32
        with torch.autocast(**amp):
            fmaps = self.model.track_head.feature_extractor(tokens, x, ps_idx)
            q = [torch.from_numpy(np.ascontiguousarray(qk, dtype=np.float32)).to(self.device) for qk in queries]
            uv, vis, conf, qv = track_from_every_view(self.model.track_head.tracker, fmaps, q, self.track_iters)
        return BackboneOutput(
            depth=depth[0, ..., 0].float().cpu().numpy(), depth_conf=depth_conf[0].float().cpu().numpy(),
            T=extrinsic_to_T(extri[0].float()).cpu().numpy(), K=vggt_K_to_centre(intri[0].float()).cpu().numpy(),
            tracks_uv=uv.cpu().numpy(), tracks_vis=vis.cpu().numpy(), tracks_conf=conf.cpu().numpy(),
            tracks_query_view=qv.cpu().numpy())

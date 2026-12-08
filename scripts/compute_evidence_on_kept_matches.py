from __future__ import annotations

import argparse
import dataclasses
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from georeflect.backbones.store import load_group
from georeflect.data.locate import config_name, find_files
from georeflect.estimates import InitialEstimate
from georeflect.evidence import EvidenceConfig, needs_images, tuple_evidence
from georeflect.runmeta import run_metadata
from georeflect.trained_correctors.inputs import InputStore
from georeflect.trained_correctors.kept_matches import (NEEDS_CORRECTOR, KeptMatchesEstimate, KeptMatchEvidenceConfig, kept_matches,
                                                        pair_lengths, tuple_pair_keep)
from georeflect.trained_correctors.training import load_checkpoint
from georeflect.trained_correctors.variants import TrainedCorrector

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the table sits where scripts/compute_evidence.py puts a backbone table, so a diagnoser config can name it in 'evidence'
SOURCE = "backbone"


def held_out_checkpoints(roots: List[str], corrector: str, tuples_name: str) -> Dict[str, str]:
    # scene -> the checkpoint of the round that holds the scene out
    found = find_files(roots, corrector, tuples_name, "fold_*", "checkpoint.pt")
    assert found, f"no checkpoints '{corrector}/{tuples_name}/fold_*/checkpoint.pt' under {roots}; run scripts/train_corrector.py first"
    by_scene: Dict[str, str] = {}
    for path in found:
        for scene in torch.load(path, map_location="cpu", weights_only=True)["scenes"]["test"]:
            assert scene not in by_scene, f"scene '{scene}' is held out by two checkpoints: {by_scene[scene]} and {path}"
            by_scene[scene] = path
    return by_scene


def scene_store(path: str, vcfg: EvidenceConfig, device: str) -> InputStore:
    store = InputStore([path], device, maps=False)
    stored = store.meta["evidence_config"]
    assert float(stored["tau_vis"]) == vcfg.tau_vis and int(stored["min_matches"]) == vcfg.min_matches, \
        (f"the corrector inputs were built with tau_vis {stored['tau_vis']} and min_matches {stored['min_matches']}, the evidence "
         f"config has {vcfg.tau_vis} and {vcfg.min_matches}; the two must see the same matches and keep the same pairs whole")
    return store


def scene_rows(scene: str, group_files: List[str], store: InputStore, keep: np.ndarray, vcfg: EvidenceConfig,
               max_tuples_per_group: int) -> List[dict]:
    rows_of = store.pairs.groupby("tuple_name").indices
    rows = []
    for g in sorted(group_files):
        records, _ = load_group(g)
        for tname in sorted(records)[:max_tuples_per_group or None]:
            assert tname in rows_of, f"tuple '{tname}' of {g} is not in the corrector inputs of scene '{scene}'; rebuild them for these tuples"
            est = InitialEstimate.from_record(tname, records[tname])
            pair_keep = tuple_pair_keep(store, keep, rows_of[tname])
            kept = KeptMatchesEstimate(**{f.name: getattr(est, f.name) for f in dataclasses.fields(est)}, pair_keep=pair_keep)
            idx = est.frame_indices
            rows += [{"scene": scene, "n_views": est.n_views, "tuple_name": tname, "frame_i": int(idx[r["view_i"]]),
                      "frame_j": int(idx[r["view_j"]]), **r, "matches_before_filter": int(len(pair_keep[(r["view_i"], r["view_j"])]))}
                     for r in tuple_evidence(kept, vcfg)]
    return rows


# New - 2026-11-22: the evidence of every pair, computed on the matches a filter keeps instead of on all matches of the backbone
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="kept match evidence config")
    p.add_argument("--tuples", required=True)
    p.add_argument("--backbone-roots", nargs="+", required=True, help="searched recursively for <backbone>/<tuples>/*.npz")
    p.add_argument("--inputs-roots", nargs="+", required=True, help="searched recursively for <corrector inputs>/<tuples>/*.npz")
    p.add_argument("--run-roots", nargs="*", default=[], help="searched recursively for the match corrector's checkpoints")
    p.add_argument("--out-root", required=True)
    p.add_argument("--max-tuples-per-group", type=int, default=0, help="0 = all")
    # shards split the scenes and write the same relative path, so give each its own --out-root
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=128, help="pairs per batch of the match corrector")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    assert 0 <= a.shard < a.num_shards, (a.shard, a.num_shards)
    cfg = KeptMatchEvidenceConfig.from_json(a.config)
    vcfg = EvidenceConfig.from_json(os.path.join(REPO, "configs", "evidence", f"{cfg.evidence}.json"))
    assert not needs_images(vcfg), f"evidence groups {vcfg.extra_groups} need the images; this script recomputes only what depends on the matches"
    name, tuples_name = config_name(a.config), config_name(a.tuples)
    groups = [f for f in find_files(a.backbone_roots, vcfg.backbone, tuples_name, "*.npz") if not f.endswith(".partial.npz")]
    assert groups, f"no backbone outputs '{vcfg.backbone}/{tuples_name}/*.npz' under {a.backbone_roots}"
    by_scene = defaultdict(list)
    for g in groups:
        by_scene[os.path.basename(g).split("__n")[0]].append(g)
    scenes = sorted(by_scene)[a.shard::a.num_shards]
    inputs = {os.path.splitext(os.path.basename(f))[0]: f for f in find_files(a.inputs_roots, cfg.inputs, tuples_name, "*.npz")}
    missing = [s for s in scenes if s not in inputs]
    assert not missing, f"no corrector inputs '{cfg.inputs}/{tuples_name}/<scene>.npz' under {a.inputs_roots} for scenes {missing}"
    uses_corrector = cfg.match_filter in NEEDS_CORRECTOR
    checkpoints = held_out_checkpoints(a.run_roots, cfg.match_corrector, tuples_name) if uses_corrector else {}
    unheld = [s for s in scenes if uses_corrector and s not in checkpoints]
    assert not unheld, f"no checkpoint of '{cfg.match_corrector}' holds out the scenes {unheld}; train those rounds first"
    print(json.dumps({"kept_match_evidence": name, "tuples": tuples_name, "scenes": scenes, "shard": a.shard, "num_shards": a.num_shards,
                      **dataclasses.asdict(cfg)}), flush=True)
    rows = []
    for scene in scenes:
        store = scene_store(inputs[scene], vcfg, a.device)
        corrector: Optional[TrainedCorrector] = load_checkpoint(checkpoints[scene], a.device)[0] if uses_corrector else None
        keep = kept_matches(store, cfg.match_filter, corrector, vcfg.min_matches, a.batch_size)
        print(json.dumps({"scene": scene, "pairs": len(store.pairs), "matches": int(pair_lengths(store).sum()),
                          "kept_frac": round(float(keep.mean()), 4)}), flush=True)
        rows += scene_rows(scene, by_scene[scene], store, keep, vcfg, a.max_tuples_per_group)
    df = pd.DataFrame(rows)
    out = os.path.join(a.out_root, name, SOURCE, tuples_name)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "pairs.csv"), index=False)
    with open(os.path.join(out, "meta.json"), "w") as fh:
        json.dump(run_metadata(a.config, {**dataclasses.asdict(cfg), "evidence_config": dataclasses.asdict(vcfg), "source": SOURCE,
                                          "tuples": tuples_name, "scenes": scenes, "shard": a.shard, "num_shards": a.num_shards},
                               vcfg.seed), fh, indent=1)
    print(f"{len(df)} pairs from {df.tuple_name.nunique()} tuples; kept {df.matches.sum() / max(df.matches_before_filter.sum(), 1):.3f} of the matches",
          flush=True)


if __name__ == "__main__":
    main()

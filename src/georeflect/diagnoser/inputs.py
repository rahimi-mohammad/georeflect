from __future__ import annotations

from typing import Dict, List, Set, Type

import numpy as np
import pandas as pd
import torch

from georeflect.diagnoser.data import FeatureTransform
from georeflect.diagnosis_analysis import feature_columns, require_columns
from georeflect.registry import Registry

EVIDENCE_BLOCK, EVIDENCE_ONLY = "evidence", "evidence_only"
NORMALS_BLOCK, EVIDENCE_AND_NORMALS = "normals", "evidence_and_normals"


# New - 2026-11-19: one group of input columns with its own scaling; rows carry the pair keys, so a block may read another store
class InputBlock:
    PARAMS: Set[str] = set()

    @classmethod
    def from_config(cls, config: dict, pairs: pd.DataFrame) -> "InputBlock":
        raise NotImplementedError

    def fit(self, train: pd.DataFrame) -> "InputBlock":
        raise NotImplementedError

    def __call__(self, rows: pd.DataFrame) -> torch.Tensor:
        raise NotImplementedError

    @property
    def size(self) -> int:
        raise NotImplementedError

    def state(self) -> dict:
        raise NotImplementedError

    @classmethod
    def from_state(cls, state: dict) -> "InputBlock":
        raise NotImplementedError


# New - 2026-11-19: a named input set is an ordered list of blocks, concatenated in that order
INPUT_BLOCKS: Registry[Type[InputBlock]] = Registry("input block")
INPUTS: Registry[List[str]] = Registry("diagnoser inputs")
INPUTS.register(EVIDENCE_ONLY)([EVIDENCE_BLOCK])


# New - 2026-11-20: a block made of columns of the pair table, scaled by 'feature_transform'
class ColumnBlock(InputBlock):
    def __init__(self, transform: FeatureTransform):
        self.transform = transform

    @classmethod
    def columns(cls, config: dict, pairs: pd.DataFrame) -> List[str]:
        raise NotImplementedError

    @classmethod
    def table(cls, rows: pd.DataFrame) -> pd.DataFrame:
        return rows

    @classmethod
    def from_config(cls, config: dict, pairs: pd.DataFrame) -> "ColumnBlock":
        return cls(FeatureTransform(cls.columns(config, pairs), config["feature_transform"]))

    def values(self, rows: pd.DataFrame) -> np.ndarray:
        table = self.table(rows)
        return table[require_columns(table, self.transform.features, "the checkpoint's feature scaling")].to_numpy(float)

    def fit(self, train: pd.DataFrame) -> "ColumnBlock":
        self.transform.fit(self.values(train))
        return self

    def __call__(self, rows: pd.DataFrame) -> torch.Tensor:
        return self.transform(self.values(rows))

    @property
    def size(self) -> int:
        return len(self.transform.features)

    def state(self) -> dict:
        return self.transform.state()

    @classmethod
    def from_state(cls, state: dict) -> "ColumnBlock":
        return cls(FeatureTransform.from_state(state))


# New - 2026-11-19: the columns of the feature set named by 'features'
@INPUT_BLOCKS.register(EVIDENCE_BLOCK)
class EvidenceBlock(ColumnBlock):
    @classmethod
    def columns(cls, config: dict, pairs: pd.DataFrame) -> List[str]:
        return feature_columns(pairs, config["features"])


# New - 2026-11-20: the surface-direction rotation check; its table is named next to the main one in 'evidence'
@INPUT_BLOCKS.register(NORMALS_BLOCK)
class NormalsBlock(ColumnBlock):
    RAW = ["valid_normals", "normals_matched", "normals_modes_i", "normals_modes_j", "normals_gap_max_deg",
           "normals_gap_main_deg", "normals_rotation_gap_deg", "normals_fit_residual_deg", "normals_support_frac"]
    FEATURES = ["valid_normals", "normals_fit_available", "normals_matched", "normals_modes_min", "normals_modes_max",
                "normals_gap_max_deg", "normals_gap_main_deg", "normals_rotation_gap_deg", "normals_fit_residual_deg",
                "normals_support_frac"]

    @classmethod
    def columns(cls, config: dict, pairs: pd.DataFrame) -> List[str]:
        require_columns(pairs, cls.RAW, f"input block '{NORMALS_BLOCK}'")
        return list(cls.FEATURES)

    @classmethod
    def table(cls, rows: pd.DataFrame) -> pd.DataFrame:
        # a missing rotation fit becomes the training mean after scaling, so a flag says that it was missing
        raw = rows[require_columns(rows, cls.RAW, f"input block '{NORMALS_BLOCK}'")]
        modes = raw[["normals_modes_i", "normals_modes_j"]]
        return raw.assign(normals_fit_available=raw.normals_rotation_gap_deg.notna().astype(float),
                          normals_modes_min=modes.min(axis=1), normals_modes_max=modes.max(axis=1))


INPUTS.register(EVIDENCE_AND_NORMALS)([EVIDENCE_BLOCK, NORMALS_BLOCK])


# New - 2026-11-19
class DiagnoserInputs:
    def __init__(self, name: str, blocks: Dict[str, InputBlock]):
        assert blocks, "a diagnoser needs at least one input block"
        self.name, self.blocks = name, dict(blocks)

    @classmethod
    def from_config(cls, config: dict, pairs: pd.DataFrame) -> "DiagnoserInputs":
        name, params = config.get("inputs", EVIDENCE_ONLY), config.get("inputs_params", {})
        kinds = {b: INPUT_BLOCKS[b] for b in INPUTS[name]}
        allowed = set().union(*(k.PARAMS for k in kinds.values()))
        assert set(params) == allowed, f"inputs '{name}' take inputs_params {sorted(allowed)}; got {sorted(params)}"
        return cls(name, {b: k.from_config(config, pairs) for b, k in kinds.items()})

    def fit(self, train: pd.DataFrame) -> "DiagnoserInputs":
        for block in self.blocks.values():
            block.fit(train)
        return self

    def __call__(self, rows: pd.DataFrame) -> torch.Tensor:
        parts = [block(rows) for block in self.blocks.values()]
        for (name, block), x in zip(self.blocks.items(), parts):
            assert x.dtype == torch.float32 and tuple(x.shape) == (len(rows), block.size), \
                f"input block '{name}' returned {x.dtype} {tuple(x.shape)}, expected float32 {(len(rows), block.size)}"
        return torch.cat(parts, 1)

    def layout(self) -> Dict[str, int]:
        return {name: block.size for name, block in self.blocks.items()}

    @property
    def n_features(self) -> int:
        return sum(self.layout().values())

    def evidence_transform(self) -> FeatureTransform:
        assert EVIDENCE_BLOCK in self.blocks, f"inputs '{self.name}' have no '{EVIDENCE_BLOCK}' block"
        return self.blocks[EVIDENCE_BLOCK].transform

    def state(self) -> dict:
        return {"name": self.name,
                "blocks": [{"block": name, "size": block.size, "state": block.state()} for name, block in self.blocks.items()]}

    @classmethod
    def from_state(cls, state: dict) -> "DiagnoserInputs":
        return cls(state["name"], {s["block"]: INPUT_BLOCKS[s["block"]].from_state(s["state"]) for s in state["blocks"]})

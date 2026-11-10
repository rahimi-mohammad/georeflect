# GeoReflect

Diagnosis-conditioned selective repair of feed-forward multi-view geometry.

A frozen backbone (VGGT first) predicts depth, camera poses and point tracks from
N >= 2 images. GeoReflect computes cross-view consistency evidence, diagnoses which
variable is wrong, applies a bounded repair to that variable only, and keeps the
original estimate when a calibrated gate is not confident. The research question is
whether explicit diagnosis beats diagnosis-free correction with the same budget.

## Layout

| Path | Contents |
|---|---|
| `src/georeflect/geometry.py` | SO(3) and SE(3) maps, poses, projection, reprojection, error angles |
| `src/georeflect/data/` | Dataset adapters (ETH3D), resampling to the backbone resolution, pair overlap, tuple samplers |
| `src/georeflect/backbones/` | Backbone registry, VGGT wrapper with tracks from every view, query samplers, output store |
| `src/georeflect/estimates.py`, `reference_errors.py` | G^(0) from a backbone record; depth, pose and match errors against the reference |
| `scripts/` | Entry points: `prepare_scenes.py`, `build_tuples.py`, `report_tuple_samples.py`, `fetch_checkpoint.py`, `run_backbone.py`, `measure_errors.py` |
| `configs/` | One JSON per run; every output is named after the config that made it |
| `tools/kaggle/` | Build, push and fetch Kaggle kernels that run `scripts/` on Kaggle machines |
| `tests/` | CPU unit tests |
| `docs/conventions.md` | Frames, poses, depth, pixels, updates and alignment. Read before writing code |
| `docs/data_format.md` | Prepared scenes, tuple manifests, and the per-tuple file both halves read and write |

## Setup

```
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,data,kaggle]"
.venv/bin/python -m pytest
```

VGGT runs on a GPU (Kaggle T4). Everything else runs on CPU.

## Running on Kaggle

Key files stay outside the repo. `configs/kaggle/accounts.json` maps account names to key
file names in the folder given by `GEOREFLECT_KAGGLE_CRED_DIR`.

```
export GEOREFLECT_KAGGLE_CRED_DIR=/path/to/kaggle-keys
.venv/bin/python tools/kaggle/kjob.py push   --job configs/kaggle/<job>.json
.venv/bin/python tools/kaggle/kjob.py status --job configs/kaggle/<job>.json
.venv/bin/python tools/kaggle/kjob.py output --job configs/kaggle/<job>.json
```

A job file names its account, machine (`cpu` or `gpu_t4x2`), pip packages, earlier kernels
whose outputs it reads (`kernel_sources`), and its steps; runs within a step share the machine.

The kernel embeds the working tree, so each kernel version is the exact code that ran;
its `job_summary.json` records the git revision, with `-dirty` if changes were uncommitted.
Outputs land in `outputs/kaggle/georeflect-<job>/`.

## Stage 0: is the evidence informative?

- [x] 1. Input tuples: ETH3D resampled to 518 px, pair overlap, tuples for N = 2, 4, 8; jobs `eth3d_518_prep_*`
- [ ] 2. Frozen VGGT on every tuple: `run_backbone.py`, jobs `eth3d_518_vggt_*`; Kaggle run pending
- [ ] 3. Initial estimates and their errors against the reference: `measure_errors.py`
- [ ] 4. Evidence features
- [ ] 5. Injected-fault response and natural-error separability

## Work split

| Person 1: geometric error diagnosis | Person 2: selective geometric correction |
|---|---|
| Frozen VGGT setup | Bounded repair operators (depth, pose, matching) |
| Cached depth, pose and track predictions | Correction module training |
| Geometric evidence features | Abstention gate and its calibration |
| Diagnosis module | Accuracy before and after correction |
| Classification accuracy (macro-F1) | Collateral damage |
| | Diagnosis-free correction baselines |

Proposed change: the synthetic error generator moves to Person 2. The correctors train
on it first, and every perturbation is the inverse of a repair operator. Person 1 reuses
it to train the diagnosis module.

### What Person 2 needs from Person 1

| Person 2 step | Needs from Person 1 |
|---|---|
| 1. Synthetic scenes and labeled perturbations | Nothing |
| 2. Bounded repair operators | Nothing |
| 3. Metrics, collateral damage, clean-scene harm | Nothing |
| 4. Correctors, stage 1, trained with true labels | Nothing; a reprojection-only evidence stub stands in |
| 5. Correctors on the full evidence | Evidence features `r` |
| 6. Abstention gate | Diagnosis module outputs |
| 7. Natural VGGT errors and baselines | Cached VGGT outputs with reference geometry |

## Roadmap, Person 2

- [x] 0. Repository, conventions, data format, shared geometry core (Person 1 to review)
- [ ] 1. Synthetic rigid scenes and labeled perturbations
- [ ] 2. Bounded repair operators
- [ ] 3. Metrics: accuracy before and after, collateral damage, clean-scene harm
- [ ] 4. Correctors, stage 1
- [ ] 5. Correctors on Person 1's evidence features
- [ ] 6. Abstention gate, calibration, risk-coverage
- [ ] 7. Natural VGGT errors and diagnosis-free baselines

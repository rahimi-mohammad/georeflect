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
| `src/georeflect/data/` | Dataset adapters (ETH3D; ScanNet++ DSLR with depth ray-cast from the mesh), resampling to the backbone resolution, pair overlap, tuple samplers |
| `src/georeflect/backbones/` | Backbone registry, VGGT wrapper with tracks from every view, query samplers, output store |
| `src/georeflect/estimates.py`, `reference_errors.py` | G^(0) from a backbone record; depth, pose and match errors against the reference |
| `src/georeflect/reference.py` | The reference geometry written as a G^(0), with true correspondences as tracks |
| `src/georeflect/evidence.py` | Evidence groups reproj, vis, epi, pose, scale, cycle, and the optional shape, pnp, dense, photo; each with a validity bit |
| `src/georeflect/pointmap.py` | Point-cloud accuracy and completeness after Umeyama alignment, the VGGT paper's ETH3D protocol |
| `src/georeflect/correctors.py` | Correctors for matches, rotation, translation and depth, the switches that turn them on, and the errors they leave; run by `scripts/measure_corrections.py` |
| `src/georeflect/trained_correctors/` | The trained correctors: inputs built per scene, a weighted pose step, a match classifier, a depth network, training by scene-disjoint rounds, and the abstention gates fit on held-out rounds; `pipeline.py` names what switches a corrector on (true labels, the diagnoser's flags, everywhere) and lets correctors and gates read the diagnoser's probabilities; `kept_matches.py` gives the evidence code only the matches a filter keeps |
| `src/georeflect/diagnosis_analysis.py` | Joins errors with evidence, adds symmetric and tuple-context features: error rates, fault co-occurrence, rank correlations, leave-one-scene-out AUROC and six-way scores |
| `src/georeflect/diagnoser/` | The diagnosis classifier: named variants (six classes, or four fault flags), named input blocks, feature scaling, scene-disjoint and cross-dataset splits, MLP, gradient-boosted trees, training loop, checkpoints |
| `scripts/` | Entry points: `prepare_scenes.py`, `build_tuples.py`, `report_tuple_samples.py`, `fetch_checkpoint.py`, `run_backbone.py`, `measure_errors.py`, `compute_evidence.py`, `compute_evidence_on_kept_matches.py`, `measure_corrections.py`, `build_corrector_inputs.py`, `train_corrector.py`, `eval_corrector.py`, `fit_gates.py`, `export_corrector_examples.py`, `measure_pointmaps.py`, `analyze_diagnosis.py`, `train_diagnoser.py`, `eval_diagnoser.py`, `run_tree_diagnoser.py`, `make_main_table.py`, `make_framework_figure_images.py`, `count_fault_patterns.py`, `run_tests.py` |
| `configs/` | One JSON per run; every output is named after the config that made it |
| `tools/kaggle/` | Build, push and fetch Kaggle kernels that run `scripts/` on Kaggle machines; stage private datasets (`stage_scannetpp.py`, `stage_tables.py`, `kdataset.py`) |
| `tools/make_corrector_configs.py`, `tools/make_pipeline_configs.py` | Write the trained-corrector configs of a dataset, seed and stage (`true_labels`, or `diagnoser_flags` for correctors trained on the diagnoser's output) and the pipeline configs, each named after its values |
| `tools/vision/` | The same jobs as Slurm batch jobs on the VISION cluster: `vjob.py`, job generators, environment setup, ScanNet++ download |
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
.venv/bin/python tools/kaggle/kjob.py output --job configs/kaggle/<job>.json --pattern '\.(csv|json|log|txt)$'
```

`output` pages through every output file and downloads only those whose path matches `--pattern`,
so tables and logs can be fetched without the large backbone caches.

A job file names its account, machine (`cpu` or `gpu_t4x2`), pip packages, earlier kernels
whose outputs it reads (`kernel_sources`), and its steps; runs within a step share the machine.

The kernel embeds the working tree, so each kernel version is the exact code that ran;
its `job_summary.json` records the git revision, with `-dirty` if changes were uncommitted.
Outputs land in `outputs/kaggle/georeflect-<job>/`.

## Running on VISION

The large runs go to the TAMU VISION cluster (Slurm, 8 H200 per node, 14 cores per GPU, 48 h limit).
Jobs use the same step format as Kaggle, in `configs/vision/<job>.json`, with `resources`
(`gpus`, `cpus_per_gpu`, `time`), `inputs` (earlier jobs) and `{IN}`/`{RAW}` in place of `/kaggle/input`.
`configs/vision/cluster.json` holds the login alias, the scratch root, the container image and the QoS.

```
# once per session, in Terminal with WARP connected (Duo prompt)
ssh -fNM -o ControlPath=~/.ssh/cm-vision -o ControlPersist=12h vision
.venv/bin/python tools/vision/vjob.py push   --job configs/vision/<job>.json
.venv/bin/python tools/vision/vjob.py status --job configs/vision/<job>.json
.venv/bin/python tools/vision/vjob.py output --job configs/vision/<job>.json --pattern '\.(csv|json|log|txt)$'
.venv/bin/python tools/vision/vjob.py upload --name <input name> --src <local tables folder>
```

`push` copies the working tree into `<root>/runs/<job>/code`, links each input's `out/` under
`inputs/`, and submits with `--dependency=afterok` on inputs still queued or running; it refuses
to touch a run folder that exists. Every job runs in the NGC PyTorch container with the venv built
by the setup job (`setup_env: true`, `tools/vision/setup_env.sh`, `tools/vision/requirements.txt`),
which also saves the image as a squashfs and caches the VGGT checkpoint; later jobs run offline.
`tools/vision/make_pipeline_jobs.py` writes the prepare, backbone and evaluation jobs of one tuple
set; `tools/kaggle/make_diagnoser_job.py --platform vision` writes the diagnoser jobs.
`tools/vision/download_scannetpp.py` runs the official ScanNet++ download on a login node.

## Final report

The folder `final_report/` holds the whole report and can be uploaded to Overleaf as one project:
`final_report.tex` (NeurIPS 2026 style), `neurips_2026.sty`, `figures/` and `inputs/` (the numbers of the presentation
and the rows of the main table). The files in `figures/` and `inputs/` are copies of the outputs below; after
regenerating any of them, copy them again:

```
R=final_report C=vggt_1b__eth3d__scannetpp__cut_grid_0_to_1_step_0.05__seed_0
cp docs/slides/georeflect_final_presentation__numbers.tex docs/reports/main_table__${C}__rows__*.tex $R/inputs/
cp docs/slides/georeflect_final_presentation__figure__{flagged_by_error_size,match_corrector_example__eth3d,depth_corrector_example__eth3d}.pdf \
   docs/reports/fault_venn__$C.pdf docs/reports/framework_figure__*.png $R/figures/
```

The main table (pairs with no fault and pairs with a wrong variable, for frozen VGGT, the method, the upper bound
and three ablations) is recomputed from the per-row results of four Kaggle jobs: `eth3d_518_pipelines_stage_1_seed_0_own`,
`eth3d_518_stage_2_seed_0_own`, `spp_518_pipelines_stage_1_seed_0_own`, `spp_518_pipelines_stage_2_seed_0_own`
(configs in `configs/kaggle/`, outputs fetched with `kjob.py output` into `outputs/kaggle/georeflect-<job>/`).

```
.venv/bin/python scripts/make_main_table.py --results-root outputs/kaggle --out-root docs/reports \
  --config configs/main_table/vggt_1b__eth3d__scannetpp__cut_grid_0_to_1_step_0.05__seed_0.json
```

It writes `docs/reports/main_table__<config>.csv` (fractions), `__chosen_cuts.csv` (the threshold of every corrector and round),
`__rows__main.tex` and `__rows__ablation.tex` (percentages, read by the report) and `__meta.json`.

The Venn diagram of the report (Figure 2) shows the share of the labeled pairs for each combination of wrong variables.
`scripts/count_fault_patterns.py` writes these shares from the first-stage runs of the main-table config into
`docs/reports/fault_patterns__<config>__<dataset>.csv`; `docs/reports/fault_venn__<config>.tex` reads them and is compiled
from `docs/reports` into the PDF that the report includes:

```
.venv/bin/python scripts/count_fault_patterns.py --results-root outputs/kaggle --out-root docs/reports \
  --config configs/main_table/vggt_1b__eth3d__scannetpp__cut_grid_0_to_1_step_0.05__seed_0.json
cd docs/reports && pdflatex fault_venn__vggt_1b__eth3d__scannetpp__cut_grid_0_to_1_step_0.05__seed_0.tex
```

The framework figure of the report (Figure 1) is drawn in TikZ inside `final_report/final_report.tex`. Its three images (the input pair and the
matches that the match corrector keeps) are written into `docs/reports/framework_figure__<example>__*.png` from one stored example
of the job `eth3d_518_corrector_examples_own`:

```
.venv/bin/python scripts/make_framework_figure_images.py --out-root docs/reports \
  --example outputs/kaggle/georeflect-eth3d-518-corrector-examples-own/out/corrector_examples/eth3d__diagnoser_trained__chosen_cut__fixed_p90__worse_p90__seed_0/eth3d_width_518__n_2_4_8__count_100__min_overlap_0.2__seed_0/match__fixed__delivery_area__delivery_area__n4__f_11_12_36_37__views_0_2.npz
```

## Stage 0: is the evidence informative?

- [x] 1. Input tuples: ETH3D resampled to 518 px, pair overlap, tuples for N = 2, 4, 8; jobs `eth3d_518_prep_*`; 13 scenes, 454 photos, 3,792 tuples
- [x] 2. Frozen VGGT on every tuple: `run_backbone.py`, jobs `eth3d_518_vggt_*`; 12 T4-hours, 45,392 view pairs
- [x] 3. Initial estimates and their errors against the reference: `measure_errors.py`, jobs `eth3d_518_eval_*`
- [x] 4. Evidence features: `compute_evidence.py`; zero on the reference geometry (`--source reference`)
- [x] 5a. Natural-error separability: `analyze_diagnosis.py`, jobs `eth3d_518_analysis_*`
- [ ] 5b. Injected-fault response
- [x] 6. Diagnosis classifier on natural errors: `train_diagnoser.py` then `eval_diagnoser.py`, jobs `eth3d_518_diagnoser_*`
- [x] Baseline reproduction: VGGT paper Table 3 on ETH3D, `measure_pointmaps.py` on the `uniform_random` ten-frame sets, jobs `eth3d_518_pointmap_*`
- [ ] 7. Second dataset: ScanNet++ `nvs_sem_val` (50 scenes, 60 DSLR frames each, depth ray-cast from the mesh), 40 tuples per N and scene; jobs `scannetpp_518_*`
- [ ] 8. Evidence groups shape, pnp, dense, photo and tuple context: `compute_evidence.py` with the `__plus_shape_pnp_dense_photo` config, jobs `eth3d_518_evidence_v2_*`
- [ ] 9. Diagnoser across datasets (fixed thresholds; MLP, 3 seeds, and boosted trees): `configs/diagnoser/*__absolute_*`, `configs/diagnoser_trees/`
- [x] 10. Four-flag diagnoser `multilabel_mlp` (config keys `diagnoser`, `inputs`; `docs/data_format.md`): `configs/diagnoser/*__multilabel_mlp_*`, jobs `*_diag_multilabel_*`

### Results, 2026-11-10

Held-out scene scores use leave-one-scene-out over 13 scenes, known intrinsics, and "wrong" = depth over 5%, rotation over 2 deg,
translation direction over 5 deg, more than 20% of matches off by over 4 px.

| Quantity | Value |
|---|---|
| ETH3D point-cloud error, Overall (paper 0.677) | 0.405, std 0.128 over 5 draws of ten frames per scene |
| Pairs with depth wrong / pose wrong | 19% / 23% of 38,476 |
| Pairs with a depth or pose fault where only one of the two is wrong | 76% |
| AUROC, pose-wrong vs depth-wrong: evidence / VGGT confidence / both | 0.788 / 0.603 / 0.816 |
| AUROC, rotation wrong: evidence / confidence | 0.877 / 0.746 |
| AUROC, translation wrong: evidence / confidence | 0.893 / 0.625 |
| AUROC, depth wrong: evidence / confidence | 0.727 / 0.708 |
| AUROC, matches wrong: evidence / confidence | 0.949 / 0.929 |
| Point-cloud error scoring every predicted pixel: accuracy / completeness / overall | 0.679 / 0.393 / 0.536 |
| Six-way diagnoser (MLP 64-64), held-out macro-F1: evidence / confidence / both / most-common class | 0.479 / 0.310 / 0.477 / 0.118 |
| Same, balanced accuracy: evidence / confidence (chance 0.167) | 0.573 / 0.359 |
| Six-way diagnoser on evidence, macro-F1 at width 64 / 96 / 128 | 0.479 / 0.484 / 0.493 |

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

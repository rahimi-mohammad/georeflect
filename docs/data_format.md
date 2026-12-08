# Data format

## Prepared scenes

`data/<prepare config>/scenes/<scene>.npz`, one per scene, written by `scripts/prepare_scenes.py`.
Images and reference depth are resampled from the raw data to the backbone resolution in one
step, so the stored `K` is exactly the camera of the stored pixels.

| Key | Shape | dtype | Meaning |
|---|---|---|---|
| `images` | (F, H, W, 3) | uint8 | RGB, box-filtered from the source footprint of each pixel |
| `K` | (F, 3, 3) | float32 | Pinhole intrinsics, pixel-centre convention |
| `gt_depth` | (F, H, W) | float32 | Reference z-depth, median of the valid source samples; 0 where too few samples or a depth edge |
| `gt_T` | (F, 4, 4) | float32 | Reference poses, world to camera |
| `frame_names` | (F,) | str | Source image names, sorted; a frame's index is its position here |
| `dataset`, `scene`, `meta` | () | str | `meta` is JSON with per-scene checks, e.g. agreement with SfM points |

ETH3D: the reference depth is z-depth and belongs to the original fisheye images, so images and
depth are both mapped through the THIN_PRISM_FISHEYE model into a pinhole camera with the
source focal lengths and principal point, scaled to 518 px wide.

ScanNet++ (DSLR, `configs/prepare/scannetpp_*`): `frames_per_scene` frames are taken evenly spaced in
name (capture) order from `nerfstudio/transforms.json`, skipping frames marked `is_bad`. The DSLR
camera is OPENCV_FISHEYE (`fx fy cx cy k1 k2 k3 k4`, 1752 x 1168). There is no DSLR depth: the
reference depth is the z-depth of `scans/mesh_aligned_0.05.ply`, ray-cast with Open3D through every
source pixel centre with the COLMAP pose, set invalid where `resized_anon_masks` is 0 (anonymized),
then resampled into the 518 px pinhole camera exactly like ETH3D. `meta` records the agreement of
this depth with the COLMAP points. `tools/kaggle/stage_scannetpp.py` copies the selected frames, the
mesh and the COLMAP files cut to those frames into the private Kaggle dataset the preparation job reads.

BotanicGarden (`configs/prepare/botanicgarden_*`): `scripts/extract_botanicgarden.py` downloads the VLIO bag of a sequence,
checks it against the MD5 of the data record, and keeps the left colour image (960 x 600) every `frame_spacing_m` metres, the
VLP16 and Livox points in their sensor frames with the time of every point, and the reference poses of the VLP16. A scene is
`frames_per_scene` consecutive frames of one sequence, `frame_spacing_m` apart, without fast turns, e.g. `1018_00__part_0`. The
reference depth of a frame is the nearest LiDAR point per pixel of the 518 px pinhole camera, from the points of
`lidar_half_window_s` before and after it, each moved with the pose at its own time (`lidar_depth.py`): pixels next to a clearly
nearer one are dropped as occluded, isolated pixels are dropped, small holes are filled from agreeing neighbours, depth edges
are dropped, and so are pixels that the two LiDARs see at different depths. `time_offsets_s` is added to a sensor's time before
the trajectory is read; `scripts/check_lidar_reference.py` measures the offsets and the noise of the reference.

UseGeo (`configs/prepare/usegeo_*`, added 2026-12-02): `scripts/unpack_usegeo.py` copies out of the published archives
`Dataset-<n>.zip` only the files the reader needs (`NEEDED_MEMBERS` in `usegeo.py`). A scene is one archive, `dataset_<n>`, with
every image that has an orientation, a depth map and an image. The images are `Depth_resized/undistorted_images` (1989 x 1320); the
depth maps beside them hold the distance along the ray in metres, made by the authors from the LiDAR with a Z-buffer and dense.
`depth_kind: range` turns them into z-depth with the pinhole camera chosen by `intrinsics`: `orientation_file` scales `c, x0, y0` of
`Image_orientations_dataset<n>.xyz` from the 7952 x 5304 camera images, `correction_map_nearest` / `_down` fit the camera to
`correction_area_<n>.tiff` (255 z / range, rounded to nearest or down). The pose comes from omega, phi, kappa (`rotation`;
`omega_phi_kappa` is R = Rx(omega) Ry(phi) Rz(kappa), camera axes x right, y up, z backward, camera to map) and is moved to the
OpenCV axes. Map coordinates (UTM metres) are stored relative to `meta.world_origin`, the rounded mean projection centre, so that
float32 poses keep centimetres. `scripts/check_usegeo_reference.py` reprojects the tie points per rotation convention, compares each
camera with the correction file, and carries depth and image of one view into its neighbour.

## Pair tables

`data/<prepare config>/pairs_stride_<s>_tol_<t>/<scene>.csv`, one row per frame pair `i < j`.
`overlap_i_in_j` is the fraction of valid reference pixels of `i` (every `s`-th pixel) that land
inside `j` with a z-depth within relative tolerance `t` of `j`'s reference depth. `overlap` is
the smaller direction. The table also holds the median triangulation angle of the co-visible
points, the relative rotation angle, and baseline over median depth. With `undecidable: skipped` (folder suffix
`__undecidable_skipped`), for a reference with many empty pixels, a point that lands on an empty pixel of `j` is left out:
the overlap is the share of points inside `j` times the share of the decidable ones that agree.

## Tuple manifests

`<root>/<prepare config>/tuples/<tuples config>.csv`, one row per tuple, plus `_counts.csv` and
`_meta.json` (config, seed, date, code revision). Three samplers exist: `covisible_growth`, described
below, `covisible_growth_within_bins`, which also drops tuples whose weakest link lies outside the overlap bins, and
`uniform_random`, which draws frames with no overlap constraint as the VGGT paper does. A tuple is named
`<scene>__n<N>__f_<frame indices>`, e.g. `pipes__n4__f_0_1_3_13`. Each view overlaps at least
one other view of the tuple by `min_overlap`; tuples are spread across bins of the weakest link,
the smallest over views of their best overlap inside the tuple.

## Backbone outputs

`<out>/backbone/<backbone config>/<tuples config>/<scene>__n<N>__shard_<k>_of_<K>.npz`, written by
`scripts/run_backbone.py`. The backbone config holds model settings only; the tuple set is named separately. One file holds every tuple of one scene and N in one shard; a
tuple's arrays are stored under `<tuple name>/<key>` and read back with
`georeflect.backbones.store.load_group`. Images and reference depth are not duplicated: they
come from the prepared scene through `frame_indices`. The file's `meta` is JSON with the run
metadata and the seconds spent on each tuple.

Fault labels are not stored. Code computes them from the predictions and the reference,
so thresholds can change without re-caching.

| Key | Shape | dtype | Meaning |
|---|---|---|---|
| `frame_indices` | (N,) | int16 | Frames of the prepared scene, in tuple order |
| `K` | (N, 3, 3) | float32 | Known intrinsics, pixel-centre convention, shared by prediction and reference |
| `gt_T` | (N, 4, 4) | float32 | Reference poses, world to camera |
| `pred_depth` | (N, H, W) | float16 | Backbone z-depth, backbone scale |
| `pred_depth_conf` | (N, H, W) | float16 | Backbone depth confidence, higher is more confident |
| `pred_T` | (N, 4, 4) | float32 | Backbone poses, world to camera; VGGT's world is camera 0 |
| `pred_K` | (N, 3, 3) | float32 | Backbone intrinsics, shifted to the pixel-centre convention |
| `tracks_uv` | (Q, N, 2) | float32 | Position of each track in every view, `(u, v)` |
| `tracks_vis` | (Q, N) | float16 | Visibility probability of each track in each view |
| `tracks_conf` | (Q, N) | float16 | Track confidence |
| `tracks_query_view` | (Q,) | int16 | View each track was queried from |

VGGT's tracker only queries in the first frame. To query from every view, the shared
tracking features are reordered so the query view comes first, and the outputs are put back
in tuple order. Aggregator, camera and depth outputs are computed once per tuple.

## Rules

- Pairwise matches for views i and j are the tracks visible in both, with
  `tracks_vis > tau_vis` in each. A match's confidence is the smaller of its two
  `tracks_conf` values.
- Tracks come from VGGT's tracking head or an independent matcher. They are never made
  by reprojecting `pred_depth` through `pred_T`, because then `r_reproj` is zero by
  construction.
- Prediction and reference share one resolution: VGGT's input size, 518 px wide.
- Splits are scene-disjoint.

## Result tables

Every table is written to `<out>/<config name>/<tuples config>/`, one folder per config and tuple set.

| Script | Files | One row per |
|---|---|---|
| `measure_errors.py` | `pairs.csv`, `views.csv`, `summary.csv` | view pair; view: errors of the backbone against the reference |
| `compute_evidence.py` | `<source>/.../pairs.csv`, `summary.csv` | view pair: evidence groups, validity bits, backbone confidences |
| `compute_evidence_on_kept_matches.py` | `backbone/.../pairs.csv` | view pair: the evidence groups on the matches a filter keeps |
| `measure_pointmaps.py` | `tuples.csv`, `scenes.csv`, `summary.csv` | tuple: accuracy, completeness and overall point-cloud distance after Umeyama alignment |
| `analyze_diagnosis.py` | `error_summary__*.csv`, `fault_cooccurrence__*.csv`, `spearman_feature_vs_error.csv`, `auroc_leave_one_scene_out.csv`, `six_way_leave_one_scene_out.csv`, `univariate_auroc.csv`, `headline.json` | threshold set, target, feature set |
| `run_tree_diagnoser.py` | `rounds/<fold>/model.joblib`, `<split>/predictions.csv`, `folds.csv`, `confusion_matrix.csv`, `summary.csv` | view pair; round; class |

Several tuple sets (e.g. ETH3D and ScanNet++) are read together by passing several `--tuples`; their
folder is the tuple config names joined with `__and__`.

## Evidence groups

The six fixed groups are `reproj`, `vis`, `epi`, `pose`, `scale` and `cycle`. An evidence config may
add `extra_groups` (parameters in `group_params`); each writes `valid_<group>` and columns starting
with `<group>_`. Columns ending `_i`/`_j` belong to one view, `_ij`/`_ji` to one direction.

| Group | Idea | Columns |
|---|---|---|
| `shape` | Points triangulated with the match-only pose (no `T`, no `D`); per view, the spread of `log(D / z)` around its median. The two medians share the unknown triangulation scale, so their gap is a pose-free depth-scale disagreement | `shape_log_mad_i/j`, `shape_off_frac_i/j`, `shape_scale_gap`, `shape_points` |
| `pnp` | One view's depth at the matches plus the other view's pixels give a pose (PnP); compared with the predicted pose and with the match-only rotation | `pnp_rotation_gap_deg`, `pnp_direction_gap_deg`, `pnp_scale_log_ratio`, `pnp_inlier_frac`, `pnp_essential_rotation_gap_deg`, each `_ij/_ji` |
| `dense` | Every `stride`-th pixel lifted with `D`, moved with `T`, compared with the other view's depth there (MVS consistency) | `dense_inside_frac`, `dense_consistent_frac`, `dense_front_frac`, `dense_abs_log_median`, `dense_log_median`, `dense_roundtrip_px_median`, each `_ij/_ji` |
| `photo` | The other image warped through `D` and `T`; zero-mean NCC over `window` x `window` patches (needs the images) | `photo_ncc_median`, `photo_low_ncc_frac`, `photo_valid_frac`, each `_ij/_ji` |
| `normals` | No matches, no translation: surface normals from each view's `D` where it is locally planar, their dominant directions per view, and view `i`'s directions turned by `R_ij` against view `j`'s. One shared direction bounds the rotation error from below; two that are neither parallel nor opposite give a rotation | `normals_gap_max_deg`, `normals_gap_main_deg`, `normals_rotation_gap_deg`, `normals_fit_residual_deg`, `normals_matched`, `normals_support_frac`, `normals_modes_i/j` |
| `residuals` | The matches against the predicted `D` and `T`, with no pose fitted from them (the checks of the teammate's notebook that the other groups lack), both directions pooled: their distance from the epipolar lines of `T` (no `D`); the reprojection error split into the part along the epipolar line, which a depth fault moves, and the part across it, which a depth fault cannot move; the depth of a carried match against `D` of the other view at the match; the residual after undoing the rotation only. Without a baseline (`residuals_baseline_depth_ratio` at most `min_baseline_depth_ratio`) there are no epipolar lines and `valid_residuals` is 0 | `residuals_epipolar_median_px/p90_px`, `residuals_along_median_px/p90_px`, `residuals_across_median_px/p90_px`, `residuals_across_frac_median`, `residuals_depth_log_ratio_median/p90`, `residuals_rotation_only_median_px`, `residuals_baseline_depth_ratio`, `residuals_outside_frac` |

`join_tables` adds symmetric max/min columns of these and tuple context: for a base feature, a view's
value is its median over the pairs of its tuple that contain it, and a pair gets `ctx_view_<f>_max`,
`ctx_view_<f>_min` and `ctx_tuple_<f>_median`. Feature sets name the columns a diagnoser uses
(`evidence`, `evidence_plus_<group>`, `evidence_v2`, `evidence_context`, `evidence_v2_context`, ...).

### Evidence on kept matches

New - 2026-11-22. `compute_evidence_on_kept_matches.py` recomputes the evidence of every pair on a part of its matches.
A config of `configs/kept_match_evidence/` has `evidence` (an evidence config without image groups), `inputs` (the corrector
inputs that hold the matches), `match_filter` and `match_corrector`.

| `match_filter` | Matches kept |
|---|---|
| `match_corrector` | Those the trained match corrector `match_corrector` keeps, from the round that holds the scene out |
| `reference_within_cutoff` | Those the reference places within `match_outlier_px`; an upper bound, it needs the reference |

A pair left with fewer than `min_matches` matches keeps all of them, which is the match corrector's own rule. The table goes
to `<out>/<config>/backbone/<tuples>/pairs.csv` with the columns of `compute_evidence.py`; `matches` counts the kept matches
and `matches_before_filter` all of them. A diagnoser config can name this table first in `evidence` and the tables computed
on all matches after it; those then add only the columns it lacks (`dense`, `photo`, `normals`).

## Diagnoser runs

`<out>/diagnoser_runs/<diagnoser config>/<tuples config>/fold_<k>__test_<scene>/` holds `checkpoint.pt`,
`history.csv` (one row per epoch) and `train_summary.json`. The checkpoint stores the weights together
with everything needed to reuse them: model name and constructor arguments, class names, the config,
the fold's scenes, the label thresholds resolved on its training scenes, and the feature scaling.

`eval_diagnoser.py` writes `<out>/diagnoser_eval/<diagnoser config>/<tuples config>/<split>/` with
`predictions.csv` (one row per view pair with label, prediction and class probabilities), `folds.csv`,
`confusion_matrix.csv` and `summary.csv`, which also holds the always-predict-the-most-common-class row.

Classes are actions: `clean` (leave alone), `depth`, `rotation`, `translation`, `match` (exactly that
variable is over its threshold), and `ambiguous` (more than one is).

Splitters receive one row per scene with its dataset. `leave_one_scene_out` and `fixed` ignore the
dataset. `leave_one_scene_out_of_dataset` tests each scene of `test_dataset` once and trains on the
other scenes of `train_datasets`; `scene_groups_of_dataset` tests `n_groups` groups of
`test_dataset`; `train_datasets_test_dataset` trains on whole datasets and tests on another. Validation
scenes always come from the test dataset, except in the last, so adding a training dataset leaves the
test and validation scenes unchanged.

### Diagnoser variants and inputs

A diagnoser config names two things independently. Configs without these keys are the six-class MLP on evidence only.

| Key | Chooses | Registered |
|---|---|---|
| `diagnoser`, `diagnoser_params` | the classifier variant: how targets are built, the loss, how the logits are read (`diagnoser/variants.py`) | `six_class_mlp`, `multilabel_mlp` |
| `inputs`, `inputs_params` | how a pair's input vector is built, as an ordered list of blocks that are concatenated (`diagnoser/inputs.py`) | `evidence_only` = the `evidence` block: the columns of `features`, scaled by `feature_transform` |

`multilabel_mlp` has four logits in the fixed order `match, depth, translation, rotation`. Its targets are the four fault
flags of `fault_flags` (labeler `fault_flags`), the flags the six classes are collapsed from, on the same eligible pairs.
It trains with unweighted binary cross-entropy (`class_weighting: none`) and raises a flag where the sigmoid probability
reaches `diagnoser_params.decision_thresholds[fault]`.

Its checkpoint, `train_summary.json` and the evaluation `meta.json` store `diagnoser`, `targets` (the order) and
`decision_thresholds`; the checkpoint also stores `inputs` (name, blocks, each block's size and scaling). Its tables:

| File | Content |
|---|---|
| `predictions.csv` | per pair `target_<fault>`, `p_<fault>`, `flag_<fault>` |
| `folds.csv` | per round `fault_macro_f1` and, per fault, `positive_support`, `precision`, `recall`, `f1`, `average_precision` |
| `fault_summary.csv` | one row per fault over all held-out pairs, plus `macro_average`; `fault_macro_f1` is the `f1` of that row |
| `six_class_from_flags__summary.csv`, `six_class_from_flags__confusion_matrix.csv` | the six classes rebuilt from the four flags, scored like a six-class diagnoser |

A score that needs a positive pair (recall, F1, average precision) or a raised flag (precision) is empty where there is none;
`fault_macro_f1` averages the faults that have a positive pair. These are not the six-class `macro_f1` and `accuracy`.

A new input block registers a class in `INPUT_BLOCKS` (build from the config, fit on training rows, return a float tensor
per pair table, save and restore its state) and a named list in `INPUTS`, e.g. `["evidence", "<visual block>"]`.

`run_tree_diagnoser.py` trains gradient-boosted trees (`configs/diagnoser_trees/`) on the same
splits, labels and feature sets, without scaling (the trees take missing values as they are), and
writes the same tables under `<out>/diagnoser_trees/<config>/<tuples>/<split>/`.

## Corrections

`measure_corrections.py` (config in `configs/corrections/`) applies the correctors of `src/georeflect/correctors.py`
pair by pair and writes `<out>/<corrections config>/<tuples config>/pairs.csv`, `summary.csv` and `meta.json`.
Config keys: `errors` and `evidence` name the configs that define how errors are measured and how a pose is
fitted from the matches; `thresholds` are the cutoffs; `switches` names what turns a corrector on
(`true_labels`: the measured error of its variable is over the cutoff); `order` is the order of the variables;
`correctors` lists, per variable, the registered correctors to measure. The first corrector of a variable that
is switched on feeds its result to the variables later in `order`.

| Variable | Corrector | Proposal |
|---|---|---|
| `match` | `fitted_pose_inliers` | keep the matches that agree with the pose fitted from the matches |
| `rotation` | `fitted_from_matches` | the rotation of the pose fitted from the matches |
| `rotation` | `surface_directions` | `Q R_ij`, with `Q` the rotation that turns view `i`'s surface directions onto view `j`'s (no matches) |
| `translation` | `fitted_given_rotation` | the direction that best satisfies the epipolar constraint of the kept matches, for the rotation as it stands |
| `translation` | `fitted_with_rotation` | the direction of the pose fitted from the matches |
| `depth` | `view_scale_from_matches` | one scale per view, from the kept matches triangulated with the pose as it stands |

Every corrector proposes for every pair, whatever the switches say, and nothing is clipped. `pairs.csv` holds the
errors of the unedited estimate (as in the errors table, plus `depth_abs_rel_max`), `labelled`, `switch_<variable>`,
the fitted pose (`fit_available`, `fit_parallax_deg`, `fit_inlier_frac`) and, per corrector, columns named
`<variable>__<corrector>__<field>`: `proposed` (0 when the corrector had nothing to offer; the error then stays),
the size of the edit (`step_deg`; `log_step_i/j`; `dropped_frac`) and `error_after`, in the unit of the variable's error.
`summary.csv` has one row per corrector and switch state: the share proposed, the median error before and after,
the shares that got better and worse, `fixed_frac` (switched on and under the cutoff afterwards) and `broken_frac`
(switched off and over the cutoff afterwards).

## Trained correctors

Three steps, each with its own script and config folder. Every output folder is named after its config and the tuples config.

| Script | Config | Writes |
|---|---|---|
| `build_corrector_inputs.py` | `configs/corrector_inputs/` | `<out>/<inputs config>/<tuples>/<scene>.npz` and `<scene>__depth_log_ratio.npz` |
| `train_corrector.py` | `configs/trained_correctors/` (one per variable, dataset split and seed; `tools/make_corrector_configs.py` writes them) | `<out>/<corrector config>/<tuples>/fold_<k>__test_<name>/checkpoint.pt`, `history.csv`, `train_summary.json` |
| `eval_corrector.py` | the same | `<out>/<corrector config>/<tuples>/examples.csv`, `folds.csv`, `histories.csv`, `summary.csv`, `meta.json` |
| `fit_gates.py` | `configs/pipelines/` (`tools/make_pipeline_configs.py` writes them; each names a gate config of `configs/gates/`) | `<out>/<pipeline config>/<tuples>/<corrector config>/examples.csv`, `gates.csv`, `risk_coverage.csv`, `calibration.csv`, `summary.csv`, `meta.json`; and `<out>/<pipeline config>/<tuples>/summary.csv`, `diagnosis_quality.csv`, `chain.csv`, `meta.json` |

### Corrector inputs

One scene file holds every tuple of the scene as flat arrays (`src/georeflect/trained_correctors/inputs.py`).
Nothing in it but the keys marked *reference* comes from the reference geometry.

| Keys | Shape | Meaning |
|---|---|---|
| `view_rgb`, `view_depth`, `view_conf` | (V, h, w[, 3]) | image, backbone depth and depth confidence, area-averaged to `height` x `width` |
| `view_target`, `view_weight` | (V, h, w) | *reference*: mean of `log(D_ref / (s D))` over the cell's pixels that have a reference, and the share of the cell that has one; `s` is the tuple scale of the unedited estimate |
| `view_K`, `view_K_low`, `view_T`, `view_ref_T` | (V, 3, 3), (V, 4, 4) | intrinsics at the full and the low resolution, backbone poses, *reference* poses |
| `view_abs_rel`, `view_valid_px` | (V,) | *reference*: the view's depth error as in the errors table |
| `view_modes`, `view_mode_support` | (V, S, 3), (V, S) | dominant surface directions of the view (the `normals` evidence), zero rows where absent |
| `pair_*` | (P,) | *reference*: the pair's errors as in the errors table |
| `match_offsets`, `match_uv_i/j`, `match_conf_i/j`, `match_vis_i/j`, `match_side`, `match_depth_i/j`, `match_depth_conf_i/j` | (P + 1,), (M, ...) | the matches of pair `p` are rows `match_offsets[p]` to `match_offsets[p + 1]`; `side` is 0 / 1 / 2 for a track queried in view i / view j / another view; depth is the backbone depth at the match |
| `match_epe`, `match_decidable` | (M,) | *reference*: the match's error in px (NaN where the reference does not see it in both views) |

`<scene>__depth_log_ratio.npz` holds `log_ratio` (V, H, W) int16: `log(D_ref / (s D))` at the full resolution in units of
`log_ratio_step`, and -32768 where there is no reference. The depth corrector's edit is scored on it.

### Correctors, examples and gates

A trained-corrector config names `variable`, `corrector` (registry `TRAINED[variable]` in `trained_correctors/variants.py`),
`corrector_params`, the corrector `inputs`, the `thresholds`, the `injection` (faults put on correct examples during training),
the scene `splitter` (the diagnoser's splitters) and the optimizer settings.

| Variable | Corrector | Rows | Edit |
|---|---|---|---|
| `match` | `keep_probability` | pairs | a keep-probability per match; matches under `keep_threshold` are dropped; no proposal if fewer than `min_matches` stay |
| `rotation`, `translation` | `weighted_step` | pairs | weights for the matches and the surface directions and two dampings give one damped least-squares step of the pose; the corrector applies its half of it, at most `bound_deg` |
| `depth` | `residual_unet` | views | `D exp(dD)` with `abs(dD) <= bound`, predicted at the low resolution and upsampled |

`examples.csv` has one row per pair (per view for depth) of every round's held-out scenes: the keys, `fold`, `label_on`
(the true label of the variable), `proposed`, the size of the edit (`step_deg`, `dropped_frac`, `mean_abs_log_step`),
`error_before`, `error_after`, the gate's inputs (columns starting with `gate_`), and for the pose correctors
`equal_weights__*`, the same step with every match weighted 1 and no surface directions.

`fit_gates.py` adds `switch_on`, `gate_score` (the rescaled probability that the edit reduces the error), `gate_threshold`
and `accepted`. The gate of a round is fit on the switched-on rows of the other rounds; a share of their scenes
(`calibration_scene_frac`) is held back to rescale the score and to choose the threshold, the lowest one at which at most
`max_risk` of the accepted edits made the error worse.

### Pipelines: what switches a corrector on

New - 2026-11-22. A pipeline config (`trained_correctors/pipeline.py`) has four keys.

| Key | Values | Meaning |
|---|---|---|
| `gate` | a config name in `configs/gates/` | the gate's model, calibration share and risk |
| `switch` | `true_labels`, `diagnoser_flags`, `everywhere` (registry `SWITCHES`) | the rows a corrector may edit: where the reference says the variable is wrong, where the diagnoser flags it, or all rows |
| `gate_inputs` | `evidence`, `evidence_and_diagnosis` (registry `GATE_INPUTS`) | the gate reads the `gate_*` columns, or those and the `diagnosis_p_*` columns |
| `diagnosis` | `{}` or `diagnoser`, `view_reduction`, `view_flag_at` | the diagnoser config whose held-out `predictions.csv` is the diagnosis; a view's depth probability is `view_reduction` of `p_depth` over the view's pairs, flagged at `view_flag_at` |

The diagnosis adds `diagnosis_p_match`, `diagnosis_p_depth`, `diagnosis_p_translation`, `diagnosis_p_rotation` and
`diagnosis_flag` (the flag of the corrector's own variable) to a corrector's rows; a depth row has `diagnosis_p_depth`,
`diagnosis_p_pose` (mean over the view's pairs of the larger pose probability) and `diagnosis_p_match`.

Pipeline tables: `summary.csv` has, per corrector and `gate` (`none` or `gate`), `edited_frac`, and by the true label
`wrong_fixed_frac`, `wrong_worse_frac`, `correct_broken_frac`, `edited_worse_frac`, `wrong_before_frac`, `wrong_after_frac`;
`diagnosis_quality.csv` has the recall and precision of the flags per variable; `chain.csv` has the share of pairs with no
fault (`fault_free_frac`) for `unedited`, `correctors` and `correctors_and_gates`.

### Second stage: correctors trained on the diagnoser's output

New - 2026-11-22. A trained-corrector config may also carry `switch` (default `true_labels`), `diagnosis` and `init_from`.
With `switch: diagnoser_flags` the training and validation rows are the rows the diagnoser flags (the match corrector
keeps every labelled pair), `injection` must be empty, and with `corrector_params.diagnosis_inputs: true` the network
reads the diagnoser's probabilities (four more features per match, three more channels for depth). `init_from` names the
config whose checkpoint of the same round gives the starting weights; the weights of the new inputs start at zero.
`train_corrector.py` and `eval_corrector.py` take `--diagnosis-roots` (and `--init-roots` for training).

### Examples of single edits

New - 2026-11-22. `export_corrector_examples.py` runs trained correctors on the items listed in a config of
`configs/corrector_examples/` and writes `<out>/<examples config>/<tuples>/<example name>.npz`, `examples.csv` and `meta.json`.
The config has `tuples`, `correctors`, `quantile`, `rule` (how the items were picked) and `examples`; an example names its
`variable`, `outcome`, `scene`, `tuple_name`, `view_i` and `view_j` (or `view`), `fold`, and the `error_before` and
`error_after` of the scored tables. The script fails if an exported edit does not reproduce these two errors.

| Variable | Keys of the `.npz` beside `image_*`, `K_*`, `reference_depth_*`, `frame_*` of the item's views |
|---|---|
| `match` | `uv_i`, `uv_j` (M, 2) px, `epe` (M,) px, `keep` (M,) bool, `probability` (M,), `outlier_px`, `side` (M,) 0 / 1 / 2 as in the corrector inputs, `R_reference`, `t_reference` of `T_ij` |
| `rotation`, `translation` | `R_before`, `t_before`, `R_after`, `t_after`, `R_reference`, `t_reference` of `T_ij`, `match_weight` (M,) |
| `depth` | `log_step` (H, W) log of the factor on the depth, `log_step_low` (h, w), `log_ratio` (H, W) int16 with `log_ratio_step` |

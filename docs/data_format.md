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

## Pair tables

`data/<prepare config>/pairs_stride_<s>_tol_<t>/<scene>.csv`, one row per frame pair `i < j`.
`overlap_i_in_j` is the fraction of valid reference pixels of `i` (every `s`-th pixel) that land
inside `j` with a z-depth within relative tolerance `t` of `j`'s reference depth. `overlap` is
the smaller direction. The table also holds the median triangulation angle of the co-visible
points, the relative rotation angle, and baseline over median depth.

## Tuple manifests

`<root>/<prepare config>/tuples/<tuples config>.csv`, one row per tuple, plus `_counts.csv` and
`_meta.json` (config, seed, date, code revision). Two samplers exist: `covisible_growth`, described
below, and `uniform_random`, which draws frames with no overlap constraint as the VGGT paper does. A tuple is named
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

`join_tables` adds symmetric max/min columns of these and tuple context: for a base feature, a view's
value is its median over the pairs of its tuple that contain it, and a pair gets `ctx_view_<f>_max`,
`ctx_view_<f>_min` and `ctx_tuple_<f>_median`. Feature sets name the columns a diagnoser uses
(`evidence`, `evidence_plus_<group>`, `evidence_v2`, `evidence_context`, `evidence_v2_context`, ...).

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

`run_tree_diagnoser.py` trains gradient-boosted trees (`configs/diagnoser_trees/`) on the same
splits, labels and feature sets, without scaling (the trees take missing values as they are), and
writes the same tables under `<out>/diagnoser_trees/<config>/<tuples>/<split>/`.

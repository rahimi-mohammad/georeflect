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

## Pair tables

`data/<prepare config>/pairs_stride_<s>_tol_<t>/<scene>.csv`, one row per frame pair `i < j`.
`overlap_i_in_j` is the fraction of valid reference pixels of `i` (every `s`-th pixel) that land
inside `j` with a z-depth within relative tolerance `t` of `j`'s reference depth. `overlap` is
the smaller direction. The table also holds the median triangulation angle of the co-visible
points, the relative rotation angle, and baseline over median depth.

## Tuple manifests

`data/<prepare config>/tuples/<tuples config>.csv`, one row per tuple, plus `_counts.csv` and
`_meta.json` (config, seed, date, code revision). A tuple is named
`<scene>__n<N>__f_<frame indices>`, e.g. `pipes__n4__f_0_1_3_13`. Each view overlaps at least
one other view of the tuple by `min_overlap`; tuples are spread across bins of the weakest link,
the smallest over views of their best overlap inside the tuple.

## Backbone outputs

`<out>/backbone/<backbone config>/<scene>__n<N>__shard_<k>_of_<K>.npz`, written by
`scripts/run_backbone.py`. One file holds every tuple of one scene and N in one shard; a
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

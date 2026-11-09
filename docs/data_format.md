# Data format

One tuple is N views of one scene, stored as one `np.savez_compressed` file at
`data/<dataset>/<split>/<scene>__<tuple_id>.npz`. Person 1 writes these from VGGT. The
synthetic generator writes the same keys, so every later step reads one format.

Fault labels are not stored. Code computes them from the predictions and the reference,
so thresholds can change without re-caching.

## Arrays

| Key | Shape | dtype | Meaning |
|---|---|---|---|
| `images` | (N, H, W, 3) | uint8 | RGB at the stored resolution; optional for synthetic scenes |
| `K` | (N, 3, 3) | float32 | Intrinsics in pixels, shared by prediction and reference |
| `pred_depth` | (N, H, W) | float32 | Backbone z-depth |
| `pred_depth_conf` | (N, H, W) | float32 | Backbone depth confidence, higher is more confident |
| `pred_T` | (N, 4, 4) | float32 | Backbone poses, world to camera |
| `tracks_uv` | (Q, N, 2) | float32 | Position of each track in every view, `(u, v)` |
| `tracks_vis` | (Q, N) | float32 | Visibility probability of each track in each view |
| `tracks_conf` | (Q, N) | float32 | Track confidence |
| `tracks_query_view` | (Q,) | int16 | View each track was queried from |
| `gt_depth` | (N, H, W) | float32 | Reference z-depth, 0 where invalid |
| `gt_T` | (N, 4, 4) | float32 | Reference poses, world to camera |
| `pred_K` (optional) | (N, 3, 3) | float32 | Predicted intrinsics, only if the backbone's own are used |

## Strings

Stored as numpy string arrays: `dataset`, `scene`, `split` (`train`, `val` or `test`),
`frame_ids` with shape (N,). Synthetic files add `perturbation`, a JSON list of the
injected faults; its schema is defined with the generator.

## Rules

- Pairwise matches for views i and j are the tracks visible in both, with
  `tracks_vis > tau_vis` in each. A match's confidence is the smaller of its two
  `tracks_conf` values.
- Tracks come from VGGT's tracking head or an independent matcher. They are never made
  by reprojecting `pred_depth` through `pred_T`, because then `r_reproj` is zero by
  construction.
- Prediction and reference share one resolution: VGGT's input size, 518 px wide.
- Splits are scene-disjoint.

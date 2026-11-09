# Conventions

Everything here is implemented in `src/georeflect/geometry.py` and checked in
`tests/test_geometry.py`. Change the code, the tests and this page together.

## Frames and poses

- Camera axes follow OpenCV: x right, y down, z forward. VGGT uses the same axes.
- A pose `T_i` (4x4) maps world to camera i: `X_cam_i = R_i X_world + t_i`.
  VGGT's `extrinsic` output (3x4) is the top three rows of this matrix.
- Camera centre: `C_i = -R_i^T t_i`.
- Relative pose from view i to view j: `T_ij = T_j T_i^{-1}`, so `R_ij = R_j R_i^T` and
  `t_ij = t_j - R_ij t_i`. It maps camera-i coordinates to camera-j coordinates.
- VGGT puts the world frame at camera 0. Reference poses keep their dataset's frame.
  Never compare absolute poses across the two; use relative poses (see Evaluation).

## Depth, pixels, intrinsics

- Depth is z-depth in the camera frame, not distance along the ray. Datasets that store
  ray length are converted when loaded.
- A pixel is `(u, v) = (column, row)`. Integer values are pixel centres. Homogeneous
  pixel: `p~ = (u, v, 1)`.
- `K` is in pixels at the stored resolution. The first experiments use the dataset's
  known intrinsics for both prediction and reference, so intrinsics errors cannot be
  mistaken for depth or pose errors.
- Backprojection `X = d K^{-1} p~`; projection `p = pi(K X)` with `pi(x, y, z) = (x/z, y/z)`.
- Reprojection, the proposal's `q`: `q = pi(K_j (R_ij d K_i^{-1} p~ + t_ij))`.

## Scale

VGGT's output is up to one global scale. `q(aD, R, a t) = q(D, R, t)` for every `a > 0`
(tested), so reprojection, epipolar and cycle evidence cannot see it. Predicted and
reference values are only compared after the alignment below.

## Updates used by the repair operators

- Twists are `xi = (rho, phi)`, translational part first; `se3_exp` is the 4x4 matrix
  exponential.
- Pose updates are left-multiplied: `T' = exp(xi) T`, a perturbation in the camera frame.
- Depth updates are multiplicative: `D' = D exp(dD)` with `|dD| <= b`.
- A scale update multiplies every depth and every translation by the same `s > 0`.

## Evaluation

- Pose errors use relative poses, which need no alignment. Rotation error is the angle of
  `R_ij_est R_ij_ref^T` in degrees. Translation error is the angle between `t_ij_est` and
  `t_ij_ref`, direction only.
- Depth errors use one scale per tuple, `s = median(D_ref / D^(0))` over valid pixels.
  It is computed from the unedited `G^(0)` and reused unchanged for every repaired
  estimate of that tuple, so a repair cannot improve its score by moving the alignment.

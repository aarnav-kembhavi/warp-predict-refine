# INTERFACES.md

**Version 1 (draft, 2026-11-12). Not yet agreed by all three track owners (TEAM_PLAN.md Sprint 0).**

Frozen once agreed. A change needs a pull request approved by all three owners and bumps the
version number. Source: TEAM_PLAN.md Section 4; the details below make it precise without changing it.

## 1. Conventions

| Quantity | Convention |
|---|---|
| World frame | Scene units (metres for our assets), right handed, **+Y up** (the glTF frame). |
| Camera frame | **OpenCV**: +X right, +Y down, +Z forward (into the scene). |
| Pose | 4x4 **world to camera**, float64. `x_cam = R @ x_world + t`. |
| Intrinsics `K` | 3x3 pinhole, float64: `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`. Pixel `(u, v)`: u right, v down; the centre of pixel `(i, j)` is at `(i + 0.5, j + 0.5)`. |
| Projection | `u = fx * X / Z + cx`, `v = fy * Y / Z + cy` with `(X, Y, Z)` in camera coordinates. |
| Depth | Linear view space distance **along +Z** (planar, not ray length), scene units, float32 `[H, W]`. **0 means sky / nothing rendered.** |
| Normals | World space unit vectors, float32 `[3, H, W]`. 0 vector for sky. |
| Base colour | Linear (not sRGB), float32 `[3, H, W]`, range 0 to 1. |
| Roughness, metallic | float32 `[1, H, W]` in memory, `[H, W]` on disk, range 0 to 1. |
| Images | float32, **linear**, range 0 to 1, `[C, H, W]`, on the GPU. |
| Resolution | 512 x 512 (FrameDiffuser's native size; `docs/CONVENTIONS.md` Q7). |
| Precision of the diffusion model | fp16 (Gate 0 decision 3). |
| Seeds | Every method uses the same noise seed for a given frame: `frame_seed(seed, t) = seed * 1_000_003 + t` (`src/wpr/diffusion/sequence.py`). |

Notes for the transition (not part of the frozen interface):
- The Phase 0 code in `src/wpr/raster/camera.py` uses the **OpenGL** camera frame (+Y up, looks down -Z). Converting to OpenCV is `diag(1, -1, -1, 1) @ w2c_gl`. Depth values are identical (`Z_cv = -z_gl`). Track G owns `camera.py` and decides when to switch it. The sequence pack below is already written in the OpenCV convention.
- FrameDiffuser consumes **display encoded** images (8 bit PNG, sRGB like). The `diffuse` function takes and returns linear images per this interface and does the encoding inside Track D.

## 2. Sequence on disk

```
data/seq/<scene>/<trajectory>/
  intrinsics.json      {"fx", "fy", "cx", "cy", "width", "height", "near", "far"}  (float, pixels / scene units)
  poses.npy            float64 [T, 4, 4], world to camera, OpenCV frame
  depth/00000.npy      float32 [H, W]
  normal/00000.npy     float32 [3, H, W]
  basecolor/00000.npy  float32 [3, H, W]
  roughness/00000.npy  float32 [H, W]
  metallic/00000.npy   float32 [H, W]
  fd/                  PNGs in FrameDiffuser conventions (see docs/CONVENTIONS.md)
    BaseColor/BaseColor_0000.png  Normals/Normals_0000.png  Depth/Depth_0000.png
    Roughness/Roughness_0000.png  Metallic/Metallic_0000.png
  reference/00000.npy  float32 [3, H, W] linear, lit Cycles render (frame 0 stand-in and debugging only;
                       NOT ground truth; may be omitted for frames > 0)
  meta.json            source (exporter, asset, commit), frame count, FD convention used for fd/,
                       exposure for reference/
```

Frame files are numbered with five digits from 00000. `fd/` uses FrameDiffuser's own naming with
four digits. The `fd/` folder is derived from the float buffers with `src/wpr/raster/gbuffer_io.py`
and the convention recorded in `meta.json`.

## 3. Functions

```
G   render(scene, pose, K) -> GBuffer
G   reproject(prev_out, gb_prev, gb_cur, pose_prev, pose_cur, K) -> WarpResult
D   diffuse(gb, prev_out, start=None, n_steps=10, seed=0, aligned_prev=None) -> image
G   frame_features(warp_result, pose_prev, pose_cur, state) -> Tensor[F]
E   Controller.step(features, state) -> n_steps
E   evaluate(method_config, sequence) -> run directory
```

Types:

- `GBuffer`: dataclass of GPU tensors, fields `depth [H, W]`, `normal [3, H, W]`, `basecolor [3, H, W]`, `roughness [1, H, W]`, `metallic [1, H, W]`, `mask [H, W] bool` (covered pixels). Conventions as in Section 1.
- `WarpResult`: dataclass of GPU tensors, all `[H, W]` unless stated:
  - `warped [3, H, W]` float32, the previous output resampled into the current view
  - `valid` bool
  - `reason` uint8: 0 valid, 1 out of bounds, 2 disoccluded (depth test), 3 normal test, 4 colour test, 5 sky
  - `motion` float32, pixels
  - `depth_grad` float32, local relative depth gradient
  - `spec_risk` float32, `(1 - roughness) * angle between the old and new view directions` in radians
- `diffuse`: `gb` is a `GBuffer`; `prev_out` and the result are images `[3, H, W]`. `start` is an optional image to start denoising from (warp start); `aligned_prev` optionally replaces `prev_out` as the temporal conditioning. `n_steps` is the number of denoising steps actually run.
- `frame_features`: returns float32 `[F]`. The names and order of the features are defined by **Track E** in Section 4 below and implemented by Track G.

## 4. Feature vector

Track E defines the names and order in `src/wpr/eval/features.py`:

1. `frac_valid`
2. `frac_disoccluded`
3. `frac_out_of_bounds`
4. `motion_mean`
5. `motion_p95`
6. `depth_edge_density`
7. `spec_risk_mean_valid`
8. `camera_translation`
9. `camera_rotation`
10. `frames_since_refresh`
11. `previous_steps`
12. `runtime_residual`

`frame_features()` returns these as a finite float32 tensor. The first nine
values come from the current `WarpResult` and camera poses; the final three
are supplied through controller state.

## 5. Results files

`results/<person>/<run_id>.json`, one file per run, committed by pull request (TEAM_PLAN.md Section 5,
rule 3). The schema is owned by Track E. It contains at least the `runs/index.csv` columns (PLAN.md
Section 7) plus metrics at both `delta = 0.126` and `delta = 0.063`.

## Change log

- v1 draft, 2026-11-12: written from TEAM_PLAN.md Section 4.

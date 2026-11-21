# RASTER_DRAFT.md: DRAFT CUDA tile rasterizer (branch exp/cuda-raster-draft)

**DRAFT. Not final, not a course deliverable claim.** Track G owns the rasterizer (TEAM_PLAN.md); this exists so that something real is in both courses and can be thrown away or adopted. It must not be presented as the finished rasterizer.

Files: `kernels/raster.cu` (vertex stage, binning count / scan / fill, 16x16 tile raster with shared memory batches, perspective correct depth and normals, material colour), `src/wpr/kernels/raster.py`, `tests/test_raster.py` (9 analytic tests, pass),
`scripts/blender_export_mesh.py` (Blender CPU dump of the triangle soup of BistroInterior.fbx: 1,043,077 triangles, CC BY 4.0 asset), `scripts/raster_vs_blender.py`. Tests were written before the kernel (they failed on a compile assertion first, STri size, then passed).

Not done (known gaps): no near plane clipping (triangles with any vertex nearer than 0.05 are DISCARDED), no back face culling, no texture sampling (albedo = constant mean colour of each material's base colour texture), no normal maps, no roughness or metallic, no anti-aliasing, no scene loader (the mesh comes from a one off Blender export), one view at a time, no streams, no profiling beyond wall time.

## Comparison with the Blender G-buffers (run `runs/2026-11-21_054701_raster_vs_blender`, Bistro interior, fast_turn and slow_forward packs, frames 0, 30, 60, 100, 140)

PLAN.md Phase 1 criteria, quoted for reference, not signed: coverage IoU > 0.995; depth relative error < 1e-3 on >= 99.5% of pixels; normal angular error < 1 degree median.

| traj | frame | IoU | depth rel err < 1e-3 | normal deg median | albedo mean abs err (info) | ms |
|---|---|---|---|---|---|---|
| fast_turn | 0 | 1.0000 | 0.9997 | 1.14 | 0.032 | 475 |
| fast_turn | 30 | 0.9970 | 0.9505 | 3.63 | 0.026 | 13 |
| fast_turn | 60 | 0.9980 | 0.9703 | 2.05 | 0.015 | 11 |
| fast_turn | 100 | 0.9997 | 0.9971 | 0.80 | 0.023 | 23 |
| fast_turn | 140 | 0.9972 | 0.9222 | 2.99 | 0.032 | 16 |
| slow_forward | 0 | 1.0000 | 0.9997 | 1.14 | 0.032 | 28 |
| slow_forward | 30 | 0.9795 | 0.9994 | 0.84 | 0.033 | 28 |
| slow_forward | 60 | 0.9950 | 0.9995 | 0.83 | 0.028 | 30 |
| slow_forward | 100 | 1.0000 | 0.9990 | 0.72 | 0.029 | 29 |
| slow_forward | 140 | 1.0000 | 0.9989 | 0.76 | 0.029 | 27 |

Medians over the 10 views: IoU 0.9989, depth relative error median 1.3e-6, fraction of pixels under 1e-3 relative depth error 0.9989, normal angle median 0.99 degrees (p90 14.9), albedo mean abs error 0.029 (information only).

Reading: depth agrees with Blender to about 1e-6 relative on most pixels, so the projection and visibility are right. Coverage and the depth fraction fall below the criteria on some views (worst IoU 0.979 slow_forward frame 30; worst depth fraction 0.922 fast_turn frame 140);
Blender-only pixels dominate the misses (every view has `frac_blender_only` > `frac_raster_only` in `frames.csv`), which is consistent with the discarded near plane triangles but was NOT verified (no clipped variant was run). Normal error is above 1 degree on 4 of 10 views because the Blender normal includes normal maps and the draft does not.
So: the draft passes the depth and coverage criteria on about half of the views and the normal criterion on 6 of 10; it does not meet the Phase 1 criteria as a whole. The time column is wall time of one call including the torch scan and a host sync, with a 475 ms first call (JIT build and warm up), not a benchmark.

"""Closeout step 2b sanity check: one frame (interior fast_turn frame 40) converted both ways. Channel statistics of the X->RGB inputs.
 run 1: rgbx_render.py   n_cam = R n_world * [1,-1,-1] ; irradiance None
 closeout: rgbx_render2.py n_cam = normalize(S * R n_world), S from docs/MOVE2_CONVENTIONS.md = (1,-1,-1) ; irradiance = official EXR loader output of the Blender render
 plus the two conventions the preregistered procedure rejected, for scale (raw OpenCV camera normal, and S = (-1,-1,-1))."""
import json, numpy as np, torch
from wpr import runlog
from wpr.seqio import load_pack
seq = load_pack(runlog.REPO / "data/seq/bistro_interior/fast_turn", n_frames=41)
t = 40
gb, R = seq.gb[t], seq.poses[t][:3, :3].float()
n_cv = torch.einsum("ij,jhw->ihw", R, gb.normal)
run1 = n_cv * torch.tensor([1.0, -1.0, -1.0])[:, None, None]
new = torch.nn.functional.normalize(n_cv * torch.tensor([1.0, -1.0, -1.0])[:, None, None], dim=0, eps=1e-6)
cov = gb.depth > 0
st = lambda x: {"min": float(x.min()), "mean": float(x.mean()), "max": float(x.max())}  # noqa: E731
irr = np.load(runlog.REPO / "data/rgbx_irr/fast_turn/00040.npy").astype(np.float32) / 65535.0
res = {"frame": "bistro_interior fast_turn 40",
       "normal_x_run1": st(run1[0][cov]), "normal_y_run1": st(run1[1][cov]), "normal_z_run1": st(run1[2][cov]),
       "normal_x_closeout": st(new[0][cov]), "normal_y_closeout": st(new[1][cov]), "normal_z_closeout": st(new[2][cov]),
       "max_abs_diff_run1_vs_closeout_normal": float((run1 - new)[:, cov].abs().max()),
       "norm_of_normal_run1_covered": st(run1.norm(dim=0)[cov]),
       "mean_normal_raw_opencv_rejected": [float(n_cv[i][cov].mean()) for i in range(3)],
       "mean_normal_closeout": [float(new[i][cov].mean()) for i in range(3)],
       "albedo_linear": {c: st(gb.basecolor[i][cov]) for i, c in enumerate("rgb")},
       "roughness": st(gb.roughness[0][cov]), "metallic": st(gb.metallic[0][cov]),
       "irradiance_after_official_loader": {c: st(torch.from_numpy(irr[:, :, i])) for i, c in enumerate("rgb")},
       "irradiance_run1": "None (zero latents)"}
rd = runlog.new_run("rgbx_input_stats", {"frame": "fast_turn 40"})
(rd / "summary.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1)[:2500]); print(rd)

"""measurement-v2 Step 4 fix: open loop flicker of every decoder on the SAME validation frames.

  python scripts/decoder_flicker_openloop.py configs/x_gdec.yaml

Open loop = the latent sequence is fixed (data/gdec/<val traj>/seed0_lat, the stored k = 4 latents used as
the decoders' validation set); each decoder decodes it, and only the decoder's own history (temporal
decoders, TAA) feeds back. Identical frames, warp (grid_sample of the exact reprojection, border padding)
and metrics as `gdec_train.py --temporal` validation, so the temporal rows must reproduce the
`val` values stored in their `.gdec.json` (checked and printed).
Rows: full VAE (the stored target decode), full VAE + TAA (alpha 0.4, 0.2, 0.1), stock TAESD, fine tuned
TAESD without G-buffer, temporal decoders lam 0.25, 1, 4.
Metrics per frame t >= 2 of the trajectory: flicker = mean |out_t - warp(out_t-1)| on valid pixels,
LPIPS (AlexNet) and PSNR against the full VAE decode of the same latent.
"""
import json
import sys

import lpips
import numpy as np
import torch
import torch.nn.functional as F

from wpr import config as C
from wpr import runlog
from wpr.diffusion import gdec as G

sys.path.insert(0, str(C.REPO / "scripts"))
from gdec_train import load, warp_table, wsample  # noqa: E402

CK = {"ft_nog": "runs/kaggle/m2-gdec-nog-t025/runs/gdec/gdec_nog.gdec",
      "temporal_lam0.25": "runs/kaggle/m2-gdec-nog-t025/runs/gdec/gdec_t_lam0.25.gdec",
      "temporal_lam1": "runs/kaggle/m2-gdec-t1/runs/gdec/gdec_t_lam1.gdec",
      "temporal_lam4": "runs/kaggle/m2-gdec-t4/runs/gdec/gdec_t_lam4.gdec"}


@torch.no_grad()
def main():
    cfg_path = sys.argv[1]
    cfg = C.load_config(cfg_path)
    dev = "cuda"
    root = C.REPO / "data" / "gdec"
    tr = cfg["val_trajectories"][0]
    s = cfg["data_seeds"][0]
    table = warp_table(cfg, [tr], dev)
    ts = sorted(t for (_, t) in table if (root / tr / f"seed{s}_lat" / f"{t:05d}.npy").exists())
    frames = [load((root / tr / f"seed{s}_lat" / f"{t:05d}.npy", root / tr / f"seed{s}_img" / f"{t:05d}.png",
                    root / tr / "g" / f"{t:05d}.npy"), "cpu") for t in ts]
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev)
    stock = G.build(temporal=False, device=dev)  # zero initialised injections = stock TAESD
    stock.gscale = 0.0
    models = {k: G.load(C.REPO / p, dev, torch.float32) for k, p in CK.items()}
    variants = ["vae", "vae_taa0.4", "vae_taa0.2", "vae_taa0.1", "taesd", "ft_nog",
                "temporal_lam0.25", "temporal_lam1", "temporal_lam4"]
    run_dir = runlog.new_run(f"m2_decoder_flicker_openloop_{tr}", dict(cfg, open_loop_frames=len(ts)), cfg_path)
    summary, rows = {}, []
    for v in variants:
        prev, res = None, {"flicker": [], "lpips": [], "psnr": []}
        for t, (lat, img, g) in zip(ts, frames):
            lat, img, g = lat.to(dev)[None], img.to(dev)[None], g.to(dev)[None]
            grid, valid = table[(tr, t)]
            grid, valid = grid.to(dev)[None], valid.to(dev)[None, None].float()
            if v == "vae":
                out = img
            elif v.startswith("vae_taa"):
                a = float(v[7:])
                out = img if prev is None else valid * (a * img + (1 - a) * wsample(prev, grid)) + (1 - valid) * img
            elif v == "taesd":
                out = stock(lat, g * 0).clamp(0, 1)
            elif v == "ft_nog":
                m = models[v]
                out = m(lat, g * m.gscale).clamp(0, 1)
            else:
                m = models[v]
                if prev is None:
                    z = torch.zeros_like(img)
                    out = m(lat, g, z, torch.zeros_like(valid)).clamp(0, 1)
                else:
                    out = m(lat, g, wsample(prev, grid) * valid, valid).clamp(0, 1)
            if prev is not None:
                d = (out - wsample(prev, grid)).abs().mean(1, keepdim=True)
                fl = float((d * valid).sum() / valid.sum().clamp(min=1))
                lpv = float(lp(out * 2 - 1, img * 2 - 1))
                ps = float(-10 * torch.log10(F.mse_loss(out, img).clamp(min=1e-10)))
                res["flicker"].append(fl), res["lpips"].append(lpv), res["psnr"].append(ps)
                rows.append({"variant": v, "frame": t, "flicker": fl, "lpips_vs_vae": lpv, "psnr_vs_vae": ps})
            prev = out
        summary[v] = {k: float(np.mean(x)) for k, x in res.items()}
        summary[v]["frames"] = len(res["flicker"])
        print(f"{v:18s} flicker {summary[v]['flicker']:.4f}  lpips_vs_vae {summary[v]['lpips']:.4f}  "
              f"psnr {summary[v]['psnr']:.2f}", flush=True)
    for k in ("temporal_lam0.25", "temporal_lam1", "temporal_lam4"):
        logged = json.loads((C.REPO / (CK[k] + ".json")).read_text())["val"]
        summary[k]["logged_in_training"] = logged
        print(f"check {k}: flicker {summary[k]['flicker']:.4f} vs logged {logged['flicker']:.4f}", flush=True)
    runlog.write_frames_csv(run_dir, rows)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print("run dir:", run_dir, flush=True)


if __name__ == "__main__":
    main()

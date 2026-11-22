"""E4 (evaluation half), local 3070 (decoders only, no sampling): docs/PREREG_REVISION.md.

  python scripts/revision_e4_eval.py --ext-dec <gdec_ext_nog.gdec> --int-dec <gdec_nog.gdec>

For exterior turns A, B, C: the fast configuration latents of the E3 job (`fast_lat.npy`: 3 steps, TAESD encode of B0's history, seed 0) are
decoded by stock TAESD, the interior fine tuned decoder (control) and the exterior fine tuned decoder. Per frame:
  lpips_vae_<D> = LPIPS(decode_D(latent), full VAE decode of the same latent)
  q_<D>         = LPIPS(decode_D(latent), B0_t) / median floor m_t (E1; frames with m_t < 0.01 excluded)
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from wpr import config as C
from wpr.eval import metrics
from wpr.eval import references as ref

sys.path.insert(0, str(C.REPO / "scripts"))
from decoder_eval import gdec, taesd  # noqa: E402
from revision_analyze import NEW, find_new  # noqa: E402

TURNS = {"ext_turn_A": "rev-ext-fta", "ext_turn_B": "rev-ext-ftb", "ext_turn_C": "rev-ext-ftc"}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext-dec", required=True)
    ap.add_argument("--int-dec", required=True)
    args = ap.parse_args()
    cfg = C.load_config("configs/m2_oracle_bistro_ext.yaml")
    fd = C.build_frame_diffuser(cfg)
    dev, dt = fd.device, fd.vae.dtype
    tae, d_int, d_ext = taesd(fd), gdec(fd, args.int_dec), gdec(fd, args.ext_dec)
    out_dir = C.REPO / "docs" / "revision_csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, summ = [], []
    for label, kernel in TURNS.items():
        d = find_new(kernel)
        if d is None:
            print("missing", label)
            continue
        lat = np.load(d / "fast_lat.npy")
        b0 = np.load(d / "b0a_u8.npy")
        fl = pd.read_csv(d / "floors.csv")
        m = np.median(fl[[f"f_lpips_s{s}" for s in range(1, 11)]].values, axis=1)
        for t in range(1, len(lat)):
            z = torch.from_numpy(lat[t]).to(dev, dt)[None]
            ref_img = ref.decoder_reference(fd, z).float().clamp(0, 1)
            b = (torch.from_numpy(b0[t]).to(dev).permute(2, 0, 1).float() / 255)[None]
            g0 = torch.zeros(1, 9, 512, 512, device=dev, dtype=dt)
            imgs = {"taesd_stock": (tae.decode(z).sample.float() / 2 + 0.5).clamp(0, 1),
                    "int_ft": d_int(z, g0 * d_int.gscale).float().clamp(0, 1), "ext_ft": d_ext(z, g0 * d_ext.gscale).float().clamp(0, 1)}
            row = {"traj": label, "run": d.name, "frame": t, "floor_median10": float(m[t - 1])}
            for k, im in imgs.items():
                row[f"lpips_vae_{k}"] = metrics.lpips_distance(im, ref_img)
                row[f"lpips_b0_{k}"] = metrics.lpips_distance(im, b)
                row[f"q_{k}"] = row[f"lpips_b0_{k}"] / m[t - 1] if m[t - 1] >= 0.01 else float("nan")
            rows.append(row)
        print(label, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "e4_frames.csv", index=False)
    for label in TURNS:
        s = df[df.traj == label]
        if len(s) == 0:
            continue
        r = {"traj": label, "run": s.run.iloc[0], "n_frames": len(s), "n_near_zero": int(s.q_ext_ft.isna().sum())}
        for k in ("taesd_stock", "int_ft", "ext_ft"):
            r[f"lpips_vae_median_{k}"] = float(s[f"lpips_vae_{k}"].median())
            r[f"q_median_{k}"] = float(s[f"q_{k}"].median())
            r[f"lpips_b0_median_{k}"] = float(s[f"lpips_b0_{k}"].median())
        summ.append(r)
    sm = pd.DataFrame(summ)
    if len(sm):
        imp_q = (sm.q_median_ext_ft < sm.q_median_int_ft).sum()
        imp_v = (sm.lpips_vae_median_ext_ft < sm.lpips_vae_median_int_ft).sum()
        sm["improves_q"], sm["improves_vae"] = sm.q_median_ext_ft < sm.q_median_int_ft, sm.lpips_vae_median_ext_ft < sm.lpips_vae_median_int_ft
        print("prereg: exterior decoder improves if q lower on >=2 of 3 turns (%d) and lpips_vae lower on >=2 of 3 (%d)" % (imp_q, imp_v))
    sm.to_csv(out_dir / "e4_summary.csv", index=False)


if __name__ == "__main__":
    main()

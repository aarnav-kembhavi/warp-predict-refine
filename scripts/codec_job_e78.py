"""E7 (codec floor) and E8 (autoregression control) for ONE interior path (docs/PREREG_CODEC.md).

  python scripts/codec_job_e78.py configs/m2_oracle_bistro_int.yaml --trajectory fast_turn --dec ckpt/gdec_nog.gdec

Sequences (all 150 frames, display encoded float [0,1]): input (base colour x Lambert), codecs of the input (SD VAE mean, stock TAESD,
gdec_nog on the SD VAE mean latent, gdec_nog on the TAESD latent), B0 (autoregressive, 10 steps, seed 0), E8 frozen history runs at 10 and 3 steps.
Measures: paper Eq. 3 flicker, Gate A / paper Section VII decomposition (shares, F_lin, absolute magnitudes, direct magnitudes), band spectrum.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from wpr import config as C
from wpr import runlog
from wpr.diffusion.methods import frame0
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.eval import references as ref
from wpr.eval.flicker import flicker_l1
from wpr.raster import gbuffer_io as gio
from wpr.reproject.reproject import reproject
from wpr.seqio import load_pack, to_raw_frame

sys.path.insert(0, str(C.REPO / "scripts"))
import gate_a_demod as G  # noqa: E402
from decoder_eval import gdec, taesd  # noqa: E402
from gdec_train import wsample  # noqa: E402

DEV = "cuda"
LIGHT = np.array([0.3, 0.8, 0.5]) / np.linalg.norm([0.3, 0.8, 0.5])
GRID = [(r, e) for r in (4, 8, 16) for e in (1e-4, 1e-3, 1e-2)]
GRID_STRIDE = 3
GRID_SEQS = ("input", "codec_sdvae", "b0", "frozen10")
BAND = (0.9 / 8, 1.1 / 8)
RAD_BINS = 128


def lum(x):
    return 0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2]


def to_cpu(x):  # [1,3,H,W] -> [3,H,W] half cpu
    return x[0].detach().clamp(0, 1).half().cpu()


# ------------------------------------------------------------------ sequence generation
@torch.no_grad()
def make_input(seq, T):
    """Base colour x Lambert shading (normal . fixed light, clamp 0), gain so the median covered luminance of frame 0 is 0.18."""
    out = []
    gain = None
    l = torch.tensor(LIGHT, dtype=torch.float32, device=DEV)[:, None, None]
    for t in range(T):
        gb = seq.gb[t]
        depth = gb.depth.to(DEV)
        hit = (depth > 0) & torch.isfinite(depth)
        A = (1 - gb.metallic.to(DEV)[0])[None] * gb.basecolor.to(DEV)
        shade = (gb.normal.to(DEV) * l).sum(0, keepdim=True).clamp(min=0)
        L = A * shade * hit[None].float()
        if gain is None:
            y = (0.2126 * L[0] + 0.7152 * L[1] + 0.0722 * L[2])[hit]
            med = float(y.median())
            if med <= 0:  # Amendment 2: more than half of the covered pixels are unlit, use the median over lit pixels
                med = float(y[y > 0].median())
            gain = 0.18 / med
        out.append(G.lin_to_srgb((L * gain).clamp(0, 1)).half().cpu())
    return out, gain


@torch.no_grad()
def codec_sequences(fd, tae, dec, inp):
    dt = fd.vae.dtype
    sf = fd.vae.config.scaling_factor
    g0 = torch.zeros(1, 9, 512, 512, device=DEV, dtype=dt)
    outs = {"codec_sdvae": [], "codec_taesd": [], "codec_ft_sdenc": [], "codec_ft_taesdenc": []}
    for x in inp:
        xi = (x.to(DEV).float()[None] * 2 - 1).to(dt)
        zsd = fd.vae.encode(xi).latent_dist.mean
        outs["codec_sdvae"].append(to_cpu(((fd.vae.decode(zsd).sample.float() / 2) + 0.5)))
        zt = tae.encode(xi).latents
        outs["codec_taesd"].append(to_cpu((tae.decode(zt).sample.float() / 2 + 0.5)))
        outs["codec_ft_sdenc"].append(to_cpu(dec(zsd * sf, g0 * dec.gscale).float()))
        outs["codec_ft_taesdenc"].append(to_cpu(dec(zt, g0 * dec.gscale).float()))
    return outs


@torch.no_grad()
def fd_sequences(fd, seq, conv, cfg, T):
    """B0 autoregressive 10 steps; frozen history runs at 10 and 3 steps (history image and base colour frozen at frame 0)."""
    sky = cfg.get("sky_inject", "none")
    seed = cfg["seed"]
    img0, _ = frame0(fd, seq, conv, seed)
    h0 = quantize8(img0)
    base0 = gio.to_fd_channels(to_raw_frame(seq.gb[0].to(DEV), seq.poses[0]), conv)["basecolor"]
    b0, fr10, fr3, ar3 = [to_cpu(h0)], [to_cpu(h0)], [to_cpu(h0)], [to_cpu(h0)]
    h3, prev_base3 = h0, base0  # autoregressive 3 step run (own history), for the 3 step comparison of E8
    b0u8 = [(h0[0].clamp(0, 1).permute(1, 2, 0) * 255).round().to(torch.uint8).cpu().numpy()]
    h, prev_base = h0, base0
    t0 = time.time()
    for t in range(1, T):
        gb_cur = seq.gb[t].to(DEV)
        gbuf, base = ref.gbuffer_for(gb_cur, seq.poses[t], conv, h, prev_base, sky)
        ng, vg = fd.generators(frame_seed(seed, t))
        img, _ = ref.sample(fd, gbuf, fd.encode_image(h, generator=vg), fd.initial_noise(ng, *gbuf.shape[-2:]), 10)
        b0.append(to_cpu(img))
        h = quantize8(img)
        b0u8.append((h[0].clamp(0, 1).permute(1, 2, 0) * 255).round().to(torch.uint8).cpu().numpy())
        prev_base = base
        gb3, base3 = ref.gbuffer_for(gb_cur, seq.poses[t], conv, h3, prev_base3, sky)
        ng, vg = fd.generators(frame_seed(seed, t))
        im3, _ = ref.sample(fd, gb3, fd.encode_image(h3, generator=vg), fd.initial_noise(ng, *gb3.shape[-2:]), 3)
        ar3.append(to_cpu(im3))
        h3, prev_base3 = quantize8(im3), base3
        gbf, _ = ref.gbuffer_for(gb_cur, seq.poses[t], conv, h0, base0, sky)  # frozen image and frozen base colour
        for steps, store in ((10, fr10), (3, fr3)):
            ng, vg = fd.generators(frame_seed(seed, t))
            im, _ = ref.sample(fd, gbf, fd.encode_image(h0, generator=vg), fd.initial_noise(ng, *gbf.shape[-2:]), steps)
            store.append(to_cpu(im))
        if t % 10 == 0:
            print(f"fd sequences t={t} elapsed {time.time() - t0:.0f}s", flush=True)
    return {"b0": b0, "frozen10": fr10, "frozen3": fr3, "ar3": ar3}, np.stack(b0u8)


# ------------------------------------------------------------------ measurement
class Meter:
    def __init__(self, seq, frames):
        self.seq, self.frames = seq, frames
        self.cache = {}
        self.radial_sum = np.zeros(RAD_BINS)
        self.radial_n = 0

    def comps(self, t):
        key = (t, G.EPS_GF, G.box.__defaults__)
        if key in self.cache:
            return self.cache[key]
        O = G.srgb_to_lin(self.frames[t].to(DEV).float()[None])
        res = (O, *G.components(O, self.seq.gb[t]))
        self.cache = {k: v for k, v in self.cache.items() if k[0] >= t - 1 and k[1:] == key[1:]}
        self.cache[key] = res
        return res

    def pair(self, t, grid_cfg=None, spectrum=False):
        seq = self.seq
        prev_d, cur_d = self.frames[t - 1].to(DEV).float(), self.frames[t].to(DEV).float()
        gbp, gbc = seq.gb[t - 1].to(DEV), seq.gb[t].to(DEV)
        w = reproject(prev_d, gbp, gbc, seq.poses[t - 1], seq.poses[t], seq.K)
        row = {"frame": t, "flicker_disp": flicker_l1(cur_d[None], w.warped[None], w.valid)}
        if spectrum:
            d = ((cur_d - w.warped) * w.valid[None].float())
            P = torch.fft.fft2(lum(d)).abs() ** 2
            fy = torch.fft.fftfreq(P.shape[0], device=DEV)[:, None]
            fx = torch.fft.fftfreq(P.shape[1], device=DEV)[None, :]
            f = torch.sqrt(fx ** 2 + fy ** 2)
            tot = P[f > 0].sum()
            row["band_frac"] = float(P[(f >= BAND[0]) & (f <= BAND[1])].sum() / tot) if float(tot) > 0 else float("nan")
            row["diff_energy"] = float(tot)
            if float(tot) > 0:
                idx = torch.clamp((f / 0.5 * RAD_BINS).long(), max=RAD_BINS - 1)
                prof = torch.zeros(RAD_BINS, device=DEV).scatter_add_(0, idx.flatten(), P.flatten()) / torch.zeros(RAD_BINS, device=DEV).scatter_add_(0, idx.flatten(), torch.ones_like(P).flatten()).clamp(min=1)
                self.radial_sum += prof.cpu().numpy() / float(tot)
                self.radial_n += 1
        O, A, sl, comp, mask = self.comps(t)
        Op, Ap, slp, cp, maskp = self.comps(t - 1)
        grid, valid = w.grid[None], w.valid[None, None].float()
        vm = valid * mask * (wsample(maskp, grid) > 0.99).float()
        d = (O - wsample(Op, grid)) * vm
        dd = float((d * d).sum())
        n = float(vm.sum()) * 3
        row["F_lin"] = float(d.abs().sum()) / max(n, 1.0)
        row["n_valid_pixels"] = float(vm.sum())
        for k in ("low", "high", "R"):
            dk = (comp[k] - wsample(cp[k], grid)) * vm
            sh = float((dk * d).sum()) / max(dd, 1e-12)
            row[f"share_{k}"] = sh
            row[f"abs_share_{k}"] = sh * row["F_lin"]
            row[f"direct_{k}"] = float(dk.abs().sum()) / max(n, 1.0)
        return row


def measure_all(seq, seqs, T, out_dir):
    base_rows, grid_rows, spec_rows = [], [], []
    for name, frames in seqs.items():
        m = Meter(seq, frames)
        t0 = time.time()
        for t in range(1, T):
            r = m.pair(t, spectrum=True)
            r.update(seq=name, radius=8, eps=1e-3)
            base_rows.append(r)
        prof = m.radial_sum / max(m.radial_n, 1)
        spec_rows += [{"seq": name, "bin": i, "freq_cycles_per_px": (i + 0.5) / RAD_BINS * 0.5, "mean_fraction_of_total_power": float(p)} for i, p in enumerate(prof)]
        print(f"baseline {name} done {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(base_rows).to_csv(out_dir / "pairs_baseline.csv", index=False)
    for name in GRID_SEQS:
        if name not in seqs:
            continue
        m = Meter(seq, seqs[name])
        for r, e in GRID:
            G.box.__defaults__ = (r,)
            G.EPS_GF = e
            for t in range(GRID_STRIDE, T, GRID_STRIDE):
                row = m.pair(t)
                row.update(seq=name, radius=r, eps=e)
                grid_rows.append(row)
            print(f"grid {name} r={r} eps={e} done", flush=True)
            pd.DataFrame(grid_rows).to_csv(out_dir / "pairs_grid.csv", index=False)
        G.box.__defaults__ = (8,)
        G.EPS_GF = 1e-3
    pd.DataFrame(spec_rows).to_csv(out_dir / "spectrum_radial.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--trajectory", required=True)
    ap.add_argument("--dec", required=True)
    ap.add_argument("--frames", type=int, default=150)
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    run_dir = runlog.new_run(f"codec_e78_{cfg['scene']}_{args.trajectory}", dict(cfg, trajectory=args.trajectory, dec=args.dec, light=LIGHT.tolist(), grid=GRID, grid_stride=GRID_STRIDE), args.config)
    seq = load_pack(C.REPO / cfg["pack"] / args.trajectory, n_frames=args.frames)
    T = len(seq.gb)
    tae, dec = taesd(fd), gdec(fd, args.dec)
    seqs = {}
    inp, gain = make_input(seq, T)
    seqs["input"] = inp
    seqs.update(codec_sequences(fd, tae, dec, inp))
    # determinism check of the codecs on identical frames (static path): max abs consecutive difference of each codec output
    chk = {k: max(float((v[t] - v[t - 1]).abs().max()) for t in range(1, T)) for k, v in seqs.items() if k.startswith("codec")}
    chk["input"] = max(float((inp[t] - inp[t - 1]).abs().max()) for t in range(1, T))
    fds, b0u8 = fd_sequences(fd, seq, conv, cfg, T)
    seqs.update(fds)
    np.save(run_dir / "b0_u8.npy", b0u8)
    (run_dir / "summary.json").write_text(json.dumps({"trajectory": args.trajectory, "gain": gain, "light": LIGHT.tolist(), "frames": T - 1, "gpu": torch.cuda.get_device_name(0),
                                                       "max_abs_consecutive_difference": chk, "sequences": list(seqs)}, indent=1))
    measure_all(seq, seqs, T, run_dir)
    print("run dir", run_dir, flush=True)


if __name__ == "__main__":
    main()

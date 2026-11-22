"""Move 1 end to end quality eval (G-M1), same-history protocol (docs/EVAL_PROTOCOL.md). LOCAL 3070.

  python scripts/move1_eval.py <scene: int|ext> [--stage ref|eval|both] [--ref-run DIR] [--accel] [--frames 150]

Stage ref : B0 closed loop (10 steps, full VAE, seed 0, SD encode of its own previous 8 bit output) and, for every frame, the
            seed floor LPIPS(10 steps seed 1, same history ; B0_t). Saves B0 frames (uint8) + floors in the run dir.
Stage eval: for frame t the model sees history h_t = B0 output t-1 (same history for every configuration). Raw frame =
            3 steps + fine tuned TAESD decoder (gdec_nog), seed frame_seed(0, t). Post processors, each with its OWN
            8 bit accumulation chain (the model input never depends on them):
              raw | taa{0.1,0.2,0.4} | gtaa_ref{0.1,0.2,0.4} (PyTorch) | gtaa_cuda0.1 | freeze | blur
            FREEZE = the previous displayed raw frame shown again; BLUR = Gaussian sigma 2 of the raw frame.
Per frame and chain: flicker (valid pixels of the exact reprojection, own previous output warped), tLPIPS, quality
ratio q = LPIPS(out ; raw_t) / seed_floor_t (preregistered G-M1 (c)), the same against B0_t (supplementary), mean LPIPS map over
validity = 0 pixels (G-M1 (b)), and over the one pixel ring of valid pixels next to invalid ones (supplementary).
--accel: merged ControlLoRA + channels_last + torch.compile(reduce-overhead) (the G-M2 winner, in-pipeline 1.39x); chains as above, results go to another run dir.
"""
import argparse, json, sys
import numpy as np
import torch
import torch.nn.functional as F

from wpr import config as C
from wpr import runlog
from wpr.diffusion.methods import frame0
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.eval import metrics
from wpr.eval import references as ref
from wpr.eval.flicker import flicker_l1
from wpr.kernels import ops
from wpr.raster import gbuffer_io as gio
from wpr.reproject.gtaa_ref import resolve_ref, taa_plain
from wpr.reproject.reproject import reproject
from wpr.seqio import load_pack, to_raw_frame

sys.path.insert(0, str(C.REPO / "scripts"))
from decoder_eval import gdec, taesd  # noqa: E402

SCENES = {"int": ("configs/m2_speed.yaml", "data/seq/bistro_interior", "fast_turn", "none"),
          "ext": ("configs/m2_decoders_bistro_ext.yaml", "data/seq/bistro_exterior", "slow_forward", "prev")}
DEC = "runs/kaggle/m2-gdec-nog-t025/runs/gdec/gdec_nog.gdec"
ALPHAS = (0.1, 0.2, 0.4)


def sample_grid(img, grid):
    return F.grid_sample(img[None], grid[None], mode="bilinear", padding_mode="border", align_corners=False)[0]


def u8(x):
    return (x[0].clamp(0, 1).permute(1, 2, 0) * 255).round().to(torch.uint8)


def from_u8(a):
    return (a.permute(2, 0, 1).float() / 255)[None]


@torch.no_grad()
def stage_ref(fd, seq, conv, seed, sky, run_dir, T):
    dev = fd.device
    img0, _ = frame0(fd, seq, conv, seed)
    h = quantize8(img0)
    frames = [u8(h)]
    floors = [float("nan")]
    gb_prev = seq.gb[0].to(dev)
    prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[0]), conv)["basecolor"]
    for t in range(1, T):
        gb_cur = seq.gb[t].to(dev)
        gbuf, base = ref.gbuffer_for(gb_cur, seq.poses[t], conv, h, prev_base, sky)
        outs = []
        for s in (seed, 1):
            ng, vg = fd.generators(frame_seed(s, t))
            cond = fd.encode_image(h, generator=vg)
            outs.append(ref.sample(fd, gbuf, cond, fd.initial_noise(ng, *gbuf.shape[-2:]), 10)[0])
        floors.append(metrics.lpips_distance(outs[1], outs[0]))
        h = quantize8(outs[0])
        frames.append(u8(h))
        prev_base, gb_prev = base, gb_cur
        if t % 25 == 0:
            print("ref frame", t, flush=True)
    np.save(run_dir / "b0_frames_u8.npy", torch.stack(frames).cpu().numpy())
    np.save(run_dir / "seed_floor.npy", np.array(floors))


def chain_row(name, out, warped, valid, raw, b0, floor, ring):
    r = {}
    r[f"{name}.flicker"] = flicker_l1(out, warped[None], valid)
    r[f"{name}.tlpips"] = ref.tlpips(out, warped[None], valid)
    r[f"{name}.q_raw"] = metrics.lpips_distance(out, raw) / floor
    r[f"{name}.q_b0"] = metrics.lpips_distance(out, b0) / floor
    m = metrics.lpips_map(out, raw)
    inv = ~valid
    r[f"{name}.err_inv"] = float(m[inv].mean()) if inv.any() else float("nan")
    r[f"{name}.err_ring"] = float(m[ring].mean()) if ring.any() else float("nan")
    return r


@torch.no_grad()
def stage_eval(fd, seq, conv, seed, sky, run_dir, ref_dir, T, accel):
    dev, dt = fd.device, fd.vae.dtype
    b0u8 = torch.from_numpy(np.load(ref_dir / "b0_frames_u8.npy")).to(dev)
    floors = np.load(ref_dir / "seed_floor.npy")
    if accel:
        fd.pipe.fuse_lora()  # G-M2 accelerated UNet = merged ControlLoRA + channels_last + compile(reduce-overhead)
        fd.unet.to(memory_format=torch.channels_last)
        fd.unet.forward = torch.compile(fd.unet.forward, mode="reduce-overhead", fullgraph=False, dynamic=False)
    dec, tae = gdec(fd, DEC), taesd(fd)
    names = ["raw", *[f"taa{a}" for a in ALPHAS], *[f"gtaa_ref{a}" for a in ALPHAS], "gtaa_cuda0.1", "freeze", "blur"]
    state = {n: None for n in names}
    img0 = from_u8(b0u8[0])
    for n in names:
        state[n] = img0.clone()  # all chains start from the shared frame 0
    gb_prev = seq.gb[0].to(dev)
    prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[0]), conv)["basecolor"]
    rows, prev_raw = [], img0.clone()
    for t in range(1, T):
        gb_cur = seq.gb[t].to(dev)
        h = from_u8(b0u8[t - 1])
        gbuf, base = ref.gbuffer_for(gb_cur, seq.poses[t], conv, h, prev_base, sky)
        ng, _ = fd.generators(frame_seed(seed, t))
        cond = tae.encode(h.to(dt) * 2 - 1).latents
        lat = fd.denoise(gbuf, cond, 3, fd.initial_noise(ng, *gbuf.shape[-2:]))
        raw = dec(lat.to(dt), gbuf[:, :9].to(dt) * dec.gscale).float().clamp(0, 1)
        b0 = from_u8(b0u8[t])
        warp = reproject(state["raw"][0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
        valid = warp.valid
        # one pixel ring: valid pixels with an invalid 4 neighbour
        inv = (~valid).float()[None, None]
        ring = (F.max_pool2d(inv, 3, 1, 1)[0, 0] > 0) & valid
        floor = float(floors[t])
        row = {"frame": t, "seed_floor": floor, "frac_valid": float(valid.float().mean())}
        outs = {}
        for n in names:
            prev = state[n]
            warped = sample_grid(prev[0], warp.grid)
            if n == "raw":
                out = raw
            elif n.startswith("taa"):
                out = taa_plain(raw[0], warped, valid, float(n[3:]))[None]
            elif n.startswith("gtaa_ref"):
                out = resolve_ref(raw[0], warped, valid, float(n[8:]))[None]
            elif n == "gtaa_cuda0.1":
                o, v2, _ = ops.gtaa_cuda(raw[0], prev[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K, 0.1)
                out = o[None]
                row["gtaa_cuda_vs_ref_max_abs"] = float((out - outs["gtaa_ref0.1"]).abs().max())
            elif n == "freeze":
                out = prev_raw
            elif n == "blur":
                out = ref.gaussian_blur(raw, 2.0)
            outs[n] = out
            row.update(chain_row(n, outs[n], warped, valid, raw, b0, floor, ring))
        for n in names:
            state[n] = quantize8(outs[n])
        prev_raw = quantize8(raw)
        rows.append(row)
        prev_base, gb_prev = base, gb_cur
        if t % 25 == 0:
            print("eval frame", t, flush=True)
    runlog.write_frames_csv(run_dir, rows)
    return rows, names


def summarize(rows, names):
    s = {}
    med = lambda k: float(np.nanmedian([r[k] for r in rows]))  # noqa: E731
    p = lambda k, q: float(np.nanpercentile([r[k] for r in rows], q))  # noqa: E731
    for n in names:
        s[n] = {m: {"p10": p(f"{n}.{m}", 10), "median": med(f"{n}.{m}"), "p90": p(f"{n}.{m}", 90)}
                for m in ("flicker", "tlpips", "q_raw", "q_b0", "err_inv", "err_ring")}
        s[n]["flicker_reduction_median"] = float(np.nanmedian([1 - r[f"{n}.flicker"] / r["raw.flicker"] for r in rows]))
    s["frames"] = len(rows)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", choices=list(SCENES))
    ap.add_argument("--stage", default="both")
    ap.add_argument("--ref-run", default=None)
    ap.add_argument("--accel", action="store_true")
    ap.add_argument("--frames", type=int, default=150)
    args = ap.parse_args()
    cfg_path, pack, traj, sky = SCENES[args.scene]
    cfg = C.load_config(cfg_path)
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    seq = load_pack(C.REPO / pack / traj, n_frames=args.frames)
    T, seed = len(seq.gb), cfg["seed"]
    run_dir = runlog.new_run(f"move1_{args.scene}_{args.stage}{'_accel' if args.accel else ''}",
                             dict(cfg, scene=args.scene, trajectory=traj, stage=args.stage, accel=args.accel, frames=T,
                                  decoder=DEC, alphas=list(ALPHAS), ref_run=args.ref_run), cfg_path)
    ref_dir = run_dir
    if args.stage in ("ref", "both"):
        stage_ref(fd, seq, conv, seed, sky, run_dir, T)
    elif args.ref_run:
        ref_dir = runlog.REPO / args.ref_run
    if args.stage in ("eval", "both"):
        rows, names = stage_eval(fd, seq, conv, seed, sky, run_dir, ref_dir, T, args.accel)
        s = summarize(rows, names)
        s["gpu"] = torch.cuda.get_device_name(0)
        s["gtaa_cuda_vs_ref_max_abs_over_frames"] = max(r["gtaa_cuda_vs_ref_max_abs"] for r in rows)
        (run_dir / "summary.json").write_text(json.dumps(s, indent=1))
    print("run dir:", run_dir)


if __name__ == "__main__":
    with torch.inference_mode():
        main()

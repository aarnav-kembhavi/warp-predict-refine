"""Paper figures: paper/figs/qual_methods.png and paper/figs/qual_decomposition.png.

  python scripts/paper_figs/qual_figs.py render     # GPU: B0, fast config, TAA chains up to FRAME, both trajectories -> runs/paper_figs/cache
  python scripts/paper_figs/qual_figs.py compose    # figures from cache + saved Gate 3 frames + saved Gate A frames

Sources (nothing is drawn or retouched, every panel is a pipeline output):
  qual_methods (a) B0: re-rendered closed loop (seed 0, 10 steps, full VAE); checked against runs/*gate3*/B0_0050.png
               (b)(d)(e): re-rendered, same history protocol as move1_eval.py (raw = 3 steps + gdec_nog tiny decoder from B0's history,
                          plain TAA chains with their own 8 bit accumulation, alpha 0.4 / 0.1, starting from the shared frame 0)
               (c) warm start N = 4 aligned pixel warp: REUSED, Gate 3 run frames/B2_N4_0050.png
  qual_decomposition: REUSED, data/gdec/<traj>/seed0_img (4 step full VAE closed loop, the data of Gate A), decomposition code imported from
               scripts/gate_a_demod.py (guided filter radius 8, eps 1e-3, clamp 4, A = (1 - metallic) basecolor, linear colour).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
FRAME = 50
TRAJS = ["fast_turn", "slow_forward"]  # rows: fast_turn first, then slow_forward
CACHE = REPO / "runs" / "paper_figs" / "cache"
FIGS = REPO / "paper" / "figs"
GATE3 = {"fast_turn": "runs/2026-11-12_051825_gate3_bistro_int_fast_turn", "slow_forward": "runs/2026-11-12_043738_gate3_bistro_int_slow_forward"}
CROP = 96


def render():
    from wpr import config as C
    from wpr.diffusion.methods import frame0
    from wpr.diffusion.sequence import frame_seed, quantize8
    from wpr.eval import references as ref
    from wpr.raster import gbuffer_io as gio
    from wpr.reproject.gtaa_ref import taa_plain
    from wpr.reproject.reproject import reproject
    from wpr.seqio import load_pack, to_raw_frame
    import move1_eval as M
    from decoder_eval import gdec, taesd

    cfg = C.load_config("configs/m2_speed.yaml")
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    dev, dt = fd.device, fd.vae.dtype
    dec, tae = gdec(fd, M.DEC), taesd(fd)
    CACHE.mkdir(parents=True, exist_ok=True)
    for tr in TRAJS:
        seq = load_pack(REPO / cfg["pack"] / tr, n_frames=FRAME + 1)
        with torch.no_grad():
            img0, _ = frame0(fd, seq, conv, cfg["seed"])
            h = quantize8(img0)
            state = {"raw": h.clone(), "taa0.4": h.clone(), "taa0.1": h.clone()}
            gb_prev = seq.gb[0].to(dev)
            prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[0]), conv)["basecolor"]
            out = {}
            for t in range(1, FRAME + 1):
                gb_cur = seq.gb[t].to(dev)
                gbuf, base = ref.gbuffer_for(gb_cur, seq.poses[t], conv, h, prev_base, "none")
                ng, vg = fd.generators(frame_seed(cfg["seed"], t))
                cond = fd.encode_image(h, generator=vg)
                b0 = ref.sample(fd, gbuf, cond, fd.initial_noise(ng, *gbuf.shape[-2:]), 10)[0]
                ng2, _ = fd.generators(frame_seed(cfg["seed"], t))
                cond_t = tae.encode(h.to(dt) * 2 - 1).latents
                lat = fd.denoise(gbuf, cond_t, 3, fd.initial_noise(ng2, *gbuf.shape[-2:]))
                raw = dec(lat.to(dt), gbuf[:, :9].to(dt) * dec.gscale).float().clamp(0, 1)
                warp = reproject(state["raw"][0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
                new = {"raw": raw}
                for a in (0.4, 0.1):
                    prev = state[f"taa{a}"]
                    warped = M.sample_grid(prev[0], warp.grid)
                    new[f"taa{a}"] = taa_plain(raw[0], warped, warp.valid, a)[None]
                for k in new:
                    state[k] = quantize8(new[k])
                h = quantize8(b0)
                prev_base, gb_prev = base, gb_cur
                if t == FRAME:
                    out = {"B0": M.u8(h), "raw": M.u8(state["raw"]), "taa0.4": M.u8(state["taa0.4"]), "taa0.1": M.u8(state["taa0.1"]),
                           "frac_valid": float(warp.valid.float().mean())}
                if t % 10 == 0:
                    print(tr, "frame", t, flush=True)
        for k, v in out.items():
            if k != "frac_valid":
                np.save(CACHE / f"{tr}_{k}.npy", v.cpu().numpy())
        (CACHE / f"{tr}_meta.json").write_text(json.dumps({"frame": FRAME, "frac_valid": out["frac_valid"]}))


def finalize(path, limit=2.9e6):
    """Lanczos downsize in 5% steps only if the PNG exceeds the size limit (about 2400 px wide otherwise)."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w = im.width
    im.save(path, optimize=True)
    while path.stat().st_size > limit:
        w = int(w * 0.95)
        im.resize((w, round(im.height * w / im.width)), Image.LANCZOS).save(path, optimize=True)


def load_png(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"))


def pick_crop(img_b0, others):
    """96x96 box (stride 16, inside the image) maximising high frequency energy of B0 plus the disagreement between methods."""
    import scipy.ndimage as ndi
    g = img_b0.astype(np.float32).mean(2)
    hf = np.abs(g - ndi.gaussian_filter(g, 2.0))
    dis = np.mean([np.abs(o.astype(np.float32) - img_b0.astype(np.float32)).mean(2) for o in others], axis=0)
    score = hf / (hf.mean() + 1e-6) + dis / (dis.mean() + 1e-6)
    best, box = -1, None
    for y in range(16, 512 - CROP - 16 + 1, 16):
        for x in range(16, 512 - CROP - 16 + 1, 16):
            s = score[y:y + CROP, x:x + CROP].mean()
            if s > best:
                best, box = s, (x, y)
    return box


def compose_methods():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    titles = ["10-step reference", "3 steps + tiny decoder", "warm start, N = 4", "fast + accumulation, a = 0.4", "fast + accumulation, a = 0.1"]
    rowlab = {"fast_turn": "fast turn", "slow_forward": "slow forward"}
    log = {}
    imgs = {}
    for tr in TRAJS:
        b0 = np.load(CACHE / f"{tr}_B0.npy")
        g3 = load_png(REPO / GATE3[tr] / "frames" / f"B0_{FRAME:04d}.png")
        log[f"{tr}_B0_vs_gate3_max_abs_u8"] = int(np.abs(b0.astype(int) - g3.astype(int)).max())
        imgs[tr] = [b0, np.load(CACHE / f"{tr}_raw.npy"), load_png(REPO / GATE3[tr] / "frames" / f"B2_N4_{FRAME:04d}.png"), np.load(CACHE / f"{tr}_taa0.4.npy"), np.load(CACHE / f"{tr}_taa0.1.npy")]
    boxes = {tr: pick_crop(imgs[tr][0], imgs[tr][1:]) for tr in TRAJS}
    fig = plt.figure(figsize=(12, 9.2), dpi=200, facecolor="white")
    gs = fig.add_gridspec(4, 5, height_ratios=[1, 0.62, 1, 0.62], hspace=0.06, wspace=0.04, left=0.035, right=0.995, top=0.955, bottom=0.01)
    plt.rcParams["font.family"] = "DejaVu Sans"
    for r, tr in enumerate(TRAJS):
        x0, y0 = boxes[tr]
        for c in range(5):
            ax = fig.add_subplot(gs[2 * r, c])
            ax.imshow(imgs[tr][c], interpolation="antialiased")
            ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), CROP, CROP, fill=False, ec="#ffd400", lw=0.9))
            ax.axis("off")
            if r == 0:
                ax.set_title(titles[c], fontsize=8.5, pad=4)
            if c == 0:
                ax.text(-0.05, 0.5, rowlab[tr], transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=9)
            ax2 = fig.add_subplot(gs[2 * r + 1, c])
            ax2.imshow(imgs[tr][c][y0:y0 + CROP, x0:x0 + CROP], interpolation="nearest")
            ax2.set_xticks([]); ax2.set_yticks([])
            for s in ax2.spines.values():
                s.set_edgecolor("#ffd400"); s.set_linewidth(0.9)
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "qual_methods.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    finalize(out)
    log["boxes_xy_96px"] = {k: list(map(int, v)) for k, v in boxes.items()}
    return out, log


def compose_decomposition():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import gate_a_demod as G
    from wpr import config as C
    from wpr.reproject.reproject import reproject
    from wpr.seqio import load_pack
    from gdec_train import wsample
    cfg = C.load_config("configs/x_gdec.yaml")
    rows = []
    for tr in TRAJS:
        seq = load_pack(REPO / cfg["pack"] / tr, n_frames=cfg.get("data_frames"))
        root = REPO / "data" / "gdec" / tr / "seed0_img"
        t = FRAME
        I = G.load_img(root / f"{t:05d}.png")
        Ip = G.load_img(root / f"{t - 1:05d}.png")
        O, Op = G.srgb_to_lin(I), G.srgb_to_lin(Ip)
        gb, gbp = seq.gb[t], seq.gb[t - 1]
        A, sl, comp, mask = G.components(O, gb)
        _, _, cp, maskp = G.components(Op, gbp)
        w = reproject(torch.zeros(3, *gb.depth.shape, device=G.DEV), gbp.to(G.DEV), gb.to(G.DEV), seq.poses[t - 1], seq.poses[t], seq.K)
        grid, valid = w.grid[None], w.valid[None, None].float()
        vm = valid * mask * (wsample(maskp, grid) > 0.99).float()
        diff = ((O - wsample(Op, grid)).abs().mean(1, keepdim=True))
        tc = lambda x: x[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()  # noqa: E731
        rows.append(dict(tr=tr, O=tc(I), low=tc(G.lin_to_srgb(A * sl)), high=tc(0.5 + 4 * comp["high"]),
                         diff=diff[0, 0].cpu().numpy(), vm=vm[0, 0].cpu().numpy() > 0.5, frac_valid=float(vm.mean())))
    pooled = np.concatenate([r["diff"][r["vm"]] for r in rows])
    vmax = float(np.round(np.percentile(pooled, 99), 3))
    fig = plt.figure(figsize=(12, 6.4), dpi=200, facecolor="white")
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.045], hspace=0.05, wspace=0.04, left=0.035, right=0.93, top=0.94, bottom=0.015)
    titles = ["output O", "A × S_low", "A × S_high (0.5 + 4 × value)", "|O_t − W(O_{t−1})|"]
    rowlab = {"fast_turn": "fast turn", "slow_forward": "slow forward"}
    order = ["slow_forward", "fast_turn"]
    rows.sort(key=lambda r: order.index(r["tr"]))
    cm = plt.get_cmap("magma")
    im = None
    for r, d in enumerate(rows):
        panels = [d["O"], d["low"], d["high"]]
        for c in range(3):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(panels[c]); ax.axis("off")
            if r == 0:
                ax.set_title(titles[c], fontsize=8.5, pad=4)
            if c == 0:
                ax.text(-0.05, 0.5, rowlab[d["tr"]], transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=9)
        ax = fig.add_subplot(gs[r, 3])
        rgb = np.where(d["vm"][..., None], cm(np.clip(d["diff"] / vmax, 0, 1))[..., :3], 0.55)
        im = ax.imshow(rgb); ax.axis("off")
        if r == 0:
            ax.set_title(titles[3], fontsize=8.5, pad=4)
    cax = fig.add_subplot(gs[:, 4])
    sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.tick_params(labelsize=7)
    cax.set_position([0.948, 0.3, 0.011, 0.4])
    out = FIGS / "qual_decomposition.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    finalize(out)
    return out, {"heat_vmax": vmax, "frac_valid_used": {d["tr"]: d["frac_valid"] for d in rows}}


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("render", "all"):
        render()
    if cmd in ("compose", "all"):
        a, la = compose_methods()
        b, lb = compose_decomposition()
        print(json.dumps({"qual_methods": str(a), "qual_decomposition": str(b), **la, **lb}, indent=1))


if __name__ == "__main__":
    main()

"""Gate A (albedo/shading pivot), protocol preregistered in docs/SESSION_LOG.md (commit 1feff48). No thresholds are tuned here.

  python scripts/gate_a_demod.py configs/x_gdec.yaml            primary: indoor data/gdec, M1, M2, M3
"""
import json
import os
import sys

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from wpr import config as C
from wpr import runlog
from wpr.seqio import load_pack

sys.path.insert(0, str(C.REPO / "scripts"))
from gdec_train import warp_table, wsample  # noqa: E402

R_GF, EPS_GF, CLAMP_S = 8, 1e-3, 4.0
A_MIN = 1e-3
MBLEND = (0.1, 0.2, 0.4)
TAA = (0.4, 0.2, 0.1)
DEV = "cuda"


def srgb_to_lin(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def box(x, r=R_GF):
    return F.avg_pool2d(x, 2 * r + 1, stride=1, padding=r, count_include_pad=False)


def guided_filter(p, guide, mask):
    """Multi-channel guided filter (He et al.), masked: masked-out pixels do not contribute to any window mean.
    p [1,C,H,W], guide [1,G,H,W], mask [1,1,H,W] float. Every channel of p is filtered with the same guide."""
    den = box(mask).clamp(min=1e-6)

    def bm(x):
        return box(x * mask) / den

    G = guide.shape[1]
    mi = bm(guide)
    ii = torch.stack([torch.stack([bm(guide[:, i:i + 1] * guide[:, j:j + 1])[:, 0] for j in range(G)], 1)
                      for i in range(G)], 1)
    var = ii - mi[:, :, None] * mi[:, None] + EPS_GF * torch.eye(G, device=p.device)[None, :, :, None, None]
    var_ = var.permute(0, 3, 4, 1, 2).reshape(-1, G, G)
    out = []
    for c in range(p.shape[1]):
        pc = p[:, c:c + 1]
        mp = bm(pc)
        cov = torch.stack([bm(guide[:, i:i + 1] * pc)[:, 0] - mi[:, i] * mp[:, 0] for i in range(G)], 1)
        cov_ = cov.permute(0, 2, 3, 1).reshape(-1, G, 1)
        a = torch.linalg.solve(var_, cov_).reshape(1, *pc.shape[2:], G).permute(0, 3, 1, 2)
        b = mp - (a * mi).sum(1, keepdim=True)
        out.append((bm(a) * guide).sum(1, keepdim=True) + bm(b))
    return torch.cat(out, 1).clamp(0, CLAMP_S)


def components(O, gb):
    """O linear [1,3,H,W]. Returns A, S_low, comps (low, high, R), validity mask [1,1,H,W] float."""
    depth = gb.depth.to(DEV)
    hit = (depth > 0) & torch.isfinite(depth)
    met = gb.metallic.to(DEV)[0]
    mask = (hit & (met <= 0.5)).float()[None, None]
    bc = gb.basecolor.to(DEV)[None]
    A = (1 - met)[None, None] * bc
    d = torch.where(hit, depth, torch.zeros_like(depth))
    guide = torch.cat([(torch.log1p(d) / np.log(401.0))[None, None], (gb.normal.to(DEV)[None] + 1) / 2, bc], 1)
    s_raw = (O / A.clamp(min=A_MIN)).clamp(0, CLAMP_S) * mask
    s_low = guided_filter(s_raw, guide, mask) * mask
    s_high = (s_raw - s_low) * mask
    comp = {"low": A * s_low, "high": A * s_high, "R": (O - A * s_raw) * mask}
    return A, s_low, comp, mask


def load_img(p):
    return torch.from_numpy(np.asarray(Image.open(p), dtype=np.float32) / 255).permute(2, 0, 1)[None].to(DEV)


def stat(x):
    x = np.array(x, float)
    return {"median": float(np.median(x)), "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90)),
            "n": int(len(x))}


def dominates(f, l, pts):
    """Preregistered point rule. pts = TAA curve points (flicker, lpips) including raw, sorted by flicker."""
    if f < pts[0][0]:
        return bool(l <= pts[0][1])
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    y = ys[-1] if f >= xs[-1] else float(np.interp(f, xs, ys))
    return bool(l < y)


@torch.no_grad()
def run_traj(cfg, tr, table, lp, rows):
    root = C.REPO / os.environ.get("GATEA_ROOT", "data/gdec") / tr
    seq = load_pack(C.REPO / cfg["pack"] / tr, n_frames=cfg.get("data_frames"))
    ts = sorted(int(p.stem) for p in (root / "seed0_img").glob("*.png"))
    assert ts == list(range(ts[0], ts[0] + len(ts))), "frames not contiguous"
    m1, seed_sh, fl_sh = [], {"low": [], "high": [], "R": []}, {"low": [], "high": [], "R": []}
    prev, acc = {}, {}
    sl_out = {}
    for t in ts:
        gb = seq.gb[t]
        I0, I1 = load_img(root / "seed0_img" / f"{t:05d}.png"), load_img(root / "seed1_img" / f"{t:05d}.png")
        O0, O1 = srgb_to_lin(I0), srgb_to_lin(I1)
        A, sl0, c0, mask = components(O0, gb)
        _, _, c1, _ = components(O1, gb)

        def nrm(x):
            return float((x * mask).pow(2).sum().sqrt())

        m1.append(nrm(A * sl0) / max(nrm(O0), 1e-9))
        d = (O0 - O1) * mask
        dd = float((d * d).sum())
        row = {"traj": tr, "frame": t, "M1": m1[-1]}
        for k in seed_sh:
            seed_sh[k].append(float(((c0[k] - c1[k]) * mask * d).sum()) / max(dd, 1e-12))
            row[f"seed_{k}"] = seed_sh[k][-1]
        if (tr, t) in table and prev:
            grid, valid = table[(tr, t)]
            grid, valid = grid.to(DEV)[None], valid.to(DEV)[None, None].float()
            Op = srgb_to_lin(load_img(root / "seed0_img" / f"{t - 1:05d}.png"))
            _, _, cp, maskp = components(Op, seq.gb[t - 1])
            vm = valid * mask * (wsample(maskp, grid) > 0.99).float()
            df = (O0 - wsample(Op, grid)) * vm
            dn = float((df * df).sum())
            for k in fl_sh:
                fl_sh[k].append(float(((c0[k] - wsample(cp[k], grid)) * vm * df).sum()) / max(dn, 1e-12))
                row[f"flick_{k}"] = fl_sh[k][-1]
            outs = {"raw": I0}
            for a in TAA:
                outs[f"taa{a}"] = valid * (a * I0 + (1 - a) * wsample(prev[f"taa{a}"], grid)) + (1 - valid) * I0
            rem = O0 - A * sl0
            for a in MBLEND:
                wp = wsample(sl_out[a], grid)
                mu = F.avg_pool2d(sl0, 3, 1, 1, count_include_pad=False)
                sd = (F.avg_pool2d(sl0 ** 2, 3, 1, 1, count_include_pad=False) - mu ** 2).clamp(min=0).sqrt()
                wp = torch.minimum(torch.maximum(wp, mu - 1.5 * sd), mu + 1.5 * sd)
                sl_out[a] = valid * (a * sl0 + (1 - a) * wp) + (1 - valid) * sl0
                outs[f"m3_{a}"] = lin_to_srgb(A * sl_out[a] + rem)
            for name, out in outs.items():
                fl = float(((out - wsample(prev[name], grid)).abs().mean(1, keepdim=True) * valid).sum()
                           / valid.sum().clamp(min=1))
                lpv = float(lp(out * 2 - 1, I0 * 2 - 1))
                acc.setdefault(name, {"flicker": [], "lpips": []})
                acc[name]["flicker"].append(fl)
                acc[name]["lpips"].append(lpv)
                row[f"{name}_flicker"], row[f"{name}_lpips"] = fl, lpv
                prev[name] = out
        else:
            prev["raw"] = I0
            for a in TAA:
                prev[f"taa{a}"] = I0
            for a in MBLEND:
                sl_out[a] = sl0
                prev[f"m3_{a}"] = lin_to_srgb(A * sl0 + (O0 - A * sl0))
        rows.append(row)
    res = {"frames": len(ts), "M1": stat(m1), "M2_seed": {k: stat(v) for k, v in seed_sh.items()},
           "M2_flicker": {k: stat(v) for k, v in fl_sh.items()},
           "M3": {n: {"flicker": float(np.mean(v["flicker"])), "lpips": float(np.mean(v["lpips"])),
                      "frames": len(v["flicker"])} for n, v in acc.items()}}
    pts = sorted([(res["M3"]["raw"]["flicker"], 0.0)]
                 + [(res["M3"][f"taa{a}"]["flicker"], res["M3"][f"taa{a}"]["lpips"]) for a in TAA])
    dom = {str(a): dominates(res["M3"][f"m3_{a}"]["flicker"], res["M3"][f"m3_{a}"]["lpips"], pts) for a in MBLEND}
    res["dominates_by_point"] = dom
    res["m3_dominates_taa"] = bool(all(dom.values()))
    res["condition1_traj"] = bool(res["M2_seed"]["low"]["median"] >= 0.5 and res["M2_flicker"]["low"]["median"] >= 0.5)
    return res


def main():
    cfg = C.load_config(sys.argv[1])
    trajs = ["slow_forward", "fast_turn", "static"]
    table = warp_table(cfg, trajs, DEV)
    lp = lpips.LPIPS(net="alex", verbose=False).to(DEV)
    run_dir = runlog.new_run(os.environ.get("GATEA_NAME", "gate_a_demod_indoor"), dict(cfg, protocol="docs/SESSION_LOG.md Gate A PREREGISTRATION (1feff48)",
                                                         guided_filter={"radius": R_GF, "eps": EPS_GF}), sys.argv[1])
    rows, out = [], {}
    for tr in trajs:
        out[tr] = run_traj(cfg, tr, table, lp, rows)
        print(tr, json.dumps(out[tr], indent=1), flush=True)
    c1 = sum(v["condition1_traj"] for v in out.values()) >= 2
    c2 = sum(v["m3_dominates_taa"] for v in out.values()) >= 2
    out["condition1"], out["condition2"], out["gate_a_pass_indoor"] = bool(c1), bool(c2), bool(c1 and c2)
    runlog.write_frames_csv(run_dir, rows)
    (run_dir / "summary.json").write_text(json.dumps(out, indent=1))
    print("RESULT cond1", c1, "cond2", c2, "run", run_dir, flush=True)


if __name__ == "__main__":
    main()

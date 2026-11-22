"""E5: decomposition sensitivity (docs/PREREG_REVISION.md). Guided filter radius x epsilon sweep of the Gate A decomposition.

  python scripts/revision_e5.py configs/x_gdec.yaml

The definitions of scripts/gate_a_demod.py are imported unchanged; only the module constants R_GF (via box's default argument) and
EPS_GF are set per configuration. Same data as Gate A: data/gdec/<traj>/seed{0,1}_img, interior slow_forward, fast_turn, static.
Per configuration and trajectory: M1 median, seed shares and flicker shares (low, high, R) medians over frames.
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd
import torch

from wpr import config as C
from wpr import runlog
from wpr.seqio import load_pack

sys.path.insert(0, str(C.REPO / "scripts"))
import gate_a_demod as G  # noqa: E402
from gdec_train import warp_table, wsample  # noqa: E402

RADII = [4, 8, 16]
EPSS = [1e-4, 1e-3, 1e-2]
TRAJS = ["slow_forward", "fast_turn", "static"]


@torch.no_grad()
def run_traj(cfg, tr, table):
    root = C.REPO / "data" / "gdec" / tr
    seq = load_pack(C.REPO / cfg["pack"] / tr, n_frames=cfg.get("data_frames"))
    ts = sorted(int(p.stem) for p in (root / "seed0_img").glob("*.png"))
    m1, seed_sh, fl_sh = [], {k: [] for k in ("low", "high", "R")}, {k: [] for k in ("low", "high", "R")}
    prev = None
    for t in ts:
        gb = seq.gb[t]
        O0 = G.srgb_to_lin(G.load_img(root / "seed0_img" / f"{t:05d}.png"))
        O1 = G.srgb_to_lin(G.load_img(root / "seed1_img" / f"{t:05d}.png"))
        A, sl0, c0, mask = G.components(O0, gb)
        _, _, c1, _ = G.components(O1, gb)
        nrm = lambda x: float((x * mask).pow(2).sum().sqrt())  # noqa: E731
        m1.append(nrm(A * sl0) / max(nrm(O0), 1e-9))
        d = (O0 - O1) * mask
        dd = float((d * d).sum())
        for k in seed_sh:
            seed_sh[k].append(float(((c0[k] - c1[k]) * mask * d).sum()) / max(dd, 1e-12))
        if (tr, t) in table and prev is not None:
            grid, valid = table[(tr, t)]
            grid, valid = grid.to(G.DEV)[None], valid.to(G.DEV)[None, None].float()
            Op, cp, maskp = prev
            vm = valid * mask * (wsample(maskp, grid) > 0.99).float()
            df = (O0 - wsample(Op, grid)) * vm
            dn = float((df * df).sum())
            for k in fl_sh:
                fl_sh[k].append(float(((c0[k] - wsample(cp[k], grid)) * vm * df).sum()) / max(dn, 1e-12))
        prev = (O0, c0, mask)
    med = lambda x: float(np.median(x))  # noqa: E731
    out = {"frames": len(ts), "M1": med(m1)}
    for k in seed_sh:
        out[f"seed_{k}"] = med(seed_sh[k])
        out[f"flick_{k}"] = med(fl_sh[k])
    out["flick_n"] = len(fl_sh["low"])
    return out


def main():
    cfg = C.load_config(sys.argv[1])
    table = warp_table(cfg, TRAJS, G.DEV)
    run_dir = runlog.new_run("rev_e5_sweep", dict(cfg, radii=RADII, epsilons=EPSS, protocol="docs/PREREG_REVISION.md E5"), sys.argv[1])
    rows = []
    for r, e in itertools.product(RADII, EPSS):
        G.box.__defaults__ = (r,)
        G.EPS_GF = e
        for tr in TRAJS:
            res = run_traj(cfg, tr, table)
            rows.append({"radius": r, "eps": e, "traj": tr, **res})
            print(r, e, tr, json.dumps({k: round(v, 4) for k, v in res.items() if isinstance(v, float)}), flush=True)
        pd.DataFrame(rows).to_csv(run_dir / "e5_sweep.csv", index=False)
    print("run dir", run_dir, flush=True)


if __name__ == "__main__":
    main()

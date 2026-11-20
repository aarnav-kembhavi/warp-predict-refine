"""measurement-v2 figures.

  python scripts/m2_plots.py rk  <out.png> <oracle run dir> [...]     R_k distributions per trajectory
  python scripts/m2_plots.py dec <out.png> <decoder_eval run dir>      fidelity vs flicker per method
  python scripts/m2_plots.py forest <out.png> <oracle run dir> [...] feature Spearman with 95% CIs
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def rows(path):
    with open(path) as f:
        return [{k: float(v) if v not in ("", "nan") else float("nan") for k, v in r.items()} for r in csv.DictReader(f)]


def plot_rk(out, dirs):
    fig, axes = plt.subplots(1, len(dirs), figsize=(4.2 * len(dirs), 3.6), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], dirs):
        r = rows(Path(d) / "frames.csv")
        ks = sorted(int(c[3:]) for c in r[0] if c.startswith("R_k"))
        data = [[x[f"R_k{k}"] for x in r] for k in ks]
        try:
            ax.boxplot(data, tick_labels=[str(k) for k in ks], whis=(10, 90), showfliers=False)
        except TypeError:  # matplotlib < 3.9
            ax.boxplot(data, labels=[str(k) for k in ks], whis=(10, 90), showfliers=False)
        for m, ls in ((0.5, ":"), (1.0, "--"), (2.0, "-.")):
            ax.axhline(m, color="0.4", ls=ls, lw=0.8)
        ax.set_yscale("log")
        fz = np.median([x["R_freeze"] for x in r])
        bl = np.median([x["R_blur"] for x in r])
        ax.axhline(fz, color="#e15759", lw=1)
        ax.axhline(bl, color="#4e79a7", lw=1)
        ax.text(0.6, fz * 1.08, "FREEZE median", color="#e15759", fontsize=7)
        ax.text(0.6, bl * 1.08, "BLUR median", color="#4e79a7", fontsize=7)
        name = Path(d).name.split("_m2_oracle_")[-1]
        ax.set_title(f"{name} ({len(r)} frames)", fontsize=9)
        ax.set_xlabel("k steps")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("R_k = step effect / seed floor (p10-p90 whiskers)")
    plt.tight_layout()
    fig.savefig(out, dpi=150)


def plot_dec(out, d):
    s = json.loads((Path(d) / "summary.json").read_text())
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    groups = {"full VAE + TAA": [k for k in s if k.startswith("vae_taa")],
              "temporal decoder": [k for k in s if k.startswith("temporal_")]}
    for g, keys in groups.items():
        keys = sorted(keys, key=lambda k: s[k]["flicker"])
        if g == "full VAE + TAA" and "vae" in s:
            keys = keys + ["vae"]
            keys = sorted(keys, key=lambda k: s[k]["flicker"])
        ax.plot([s[k]["flicker"] for k in keys], [s[k]["lpips_vs_vae"] for k in keys], "o-", label=g)
        for k in keys:
            ax.annotate(k.split("_")[-1], (s[k]["flicker"], s[k]["lpips_vs_vae"]), fontsize=7, xytext=(3, 3),
                        textcoords="offset points")
    for k in s:
        if not (k.startswith("vae_taa") or k.startswith("temporal_") or k == "vae"):
            ax.plot(s[k]["flicker"], s[k]["lpips_vs_vae"], "s", label=k)
    fl = np.mean([v["flicker_floor"] for v in s.values()])
    ax.axvline(fl, color="0.5", ls=":", lw=0.8)
    ax.text(fl, ax.get_ylim()[1] * 0.95, " base colour flicker floor", fontsize=7, color="0.4")
    ax.set_xlabel("flicker (mean |out_t - warp(out_t-1)| on valid pixels)")
    ax.set_ylabel("LPIPS vs full VAE decode of the same latent")
    ax.set_title(Path(d).name, fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(out, dpi=150)


def plot_forest(out, dirs, targets=("oracle_0.5x", "R_k3")):
    """Spearman rho of each feature with each target, 95% moving block bootstrap CI, per trajectory.
    Shaded band: the pre-registered bar |rho| < 0.5."""
    an = [(Path(d).name.split("_m2_oracle_")[-1], json.loads((Path(d) / "analysis.json").read_text())) for d in dirs]
    feats = list(an[0][1]["spearman"])
    fig, axes = plt.subplots(1, len(targets), figsize=(4.6 * len(targets), 0.32 * len(feats) + 1.4), sharey=True,
                             squeeze=False)
    colors = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759"]
    for ax, tgt in zip(axes[0], targets):
        ax.axvspan(-0.5, 0.5, color="0.93", zorder=0)
        ax.axvline(0, color="0.5", lw=0.8)
        for j, (name, a) in enumerate(an):
            for i, f in enumerate(feats):
                rho, lo, hi = a["spearman"][f].get(tgt, [float("nan")] * 3)
                if rho != rho:
                    continue
                y = i + (j - (len(an) - 1) / 2) * 0.22
                ax.plot([lo, hi], [y, y], color=colors[j % 4], lw=1.4)
                ax.plot(rho, y, "o", color=colors[j % 4], ms=3.5, label=name if i == 0 else None)
        ax.set_yticks(range(len(feats)), feats, fontsize=8)
        ax.set_xlim(-1, 1)
        ax.set_xlabel(f"Spearman rho with {tgt} (95% block bootstrap)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].invert_yaxis()
    axes[0][-1].legend(fontsize=7, frameon=False, loc="lower right")
    plt.tight_layout()
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    kind, out = sys.argv[1], sys.argv[2]
    if kind == "rk":
        plot_rk(out, sys.argv[3:])
    elif kind == "forest":
        plot_forest(out, sys.argv[3:])
    else:
        plot_dec(out, sys.argv[3])

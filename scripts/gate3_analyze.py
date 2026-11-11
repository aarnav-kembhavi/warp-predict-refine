"""PROVISIONAL Gate 3 analysis: tables, plots and contact sheet from the gate3_run.py run directories.

  python scripts/gate3_analyze.py docs/gate3 runs/<slow_forward_dir> runs/<fast_turn_dir> runs/<static_dir>

Writes into the output directory:
  gate3_table.md         per trajectory, per method: mean / median LPIPS vs B0, fraction of frames within
                         delta 0.126 and 0.063, PSNR, SSIM, valid / invalid LPIPS, flicker, ms p50 / p99
  gate3_equal_steps.md   B2 N vs B1 k at equal steps: mean LPIPS and frames within each delta
  gate3_lpips_vs_steps.png, gate3_lpips_vs_time.png
  gate3_contact.png      frames 0, 50, 100, 149 for B0, B1 k=4, B2 N=4 (one block per trajectory)
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

# Reference categorical palette (dataviz skill, references/palette.md, light mode), fixed order.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
D_PRIMARY, D_STRICT = 0.126, 0.063


def load(run_dir: Path):
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    traj = cfg["trajectory"]
    frames = {}
    for csv in sorted(run_dir.glob("*.csv")):
        frames[csv.stem] = pd.read_csv(csv)
    return traj, frames


def summarize(df: pd.DataFrame) -> dict:
    secs = df["seconds"].to_numpy()[2:] if len(df) > 3 else df["seconds"].to_numpy()
    psnr = df["psnr"].replace(np.inf, np.nan)
    return {
        "lpips_mean": df["lpips"].mean(), "lpips_median": df["lpips"].median(),
        "within_0.126": (df["lpips"] <= D_PRIMARY).mean(), "within_0.063": (df["lpips"] <= D_STRICT).mean(),
        "psnr": psnr.mean(), "ssim": df["ssim"].mean(),
        "lpips_valid": df["lpips_valid"].mean(), "lpips_invalid": df["lpips_invalid"].mean(),
        "flicker": df["flicker_l1"].mean(), "frac_valid": df["frac_valid"].mean(),
        "ms_p50": np.percentile(secs, 50) * 1e3, "ms_p99": np.percentile(secs, 99) * 1e3,
        "frames": len(df),
    }


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color="#e6e5e0", linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    runs = [Path(p) for p in sys.argv[2:]]
    data = [load(r) for r in runs]

    lines = ["# PROVISIONAL Gate 3 table", "",
             "Fidelity is against B0 (10 steps from noise) for the same frame and seed, frames 1..T-1. "
             "B0 against itself is 0 by construction. Timings are indicative (see docs/NIGHT_LOG.md).", ""]
    eq = ["# PROVISIONAL: warp start (B2) vs from noise (B1) at equal steps", ""]
    summaries = {}
    for traj, frames in data:
        summaries[traj] = {m: summarize(df) for m, df in frames.items()}
        lines += [f"## {traj}", "",
                  "| method | LPIPS mean | median | within 0.126 | within 0.063 | PSNR | SSIM | LPIPS valid | LPIPS invalid | flicker L1 | ms p50 | ms p99 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        order = ["B0", "B1_k2", "B1_k4", "B1_k6", "B1_k8", "B2_N2", "B2_N4", "B2_N6", "B2_N8", "B2_N4_unaligned", "B2_N4_latent"]
        for m in order:
            if m not in summaries[traj]:
                lines.append(f"| {m} | not run | | | | | | | | | | |")
                continue
            s = summaries[traj][m]
            lines.append(f"| {m} | {s['lpips_mean']:.4f} | {s['lpips_median']:.4f} | {s['within_0.126']:.2f} | {s['within_0.063']:.2f} | "
                         f"{s['psnr']:.2f} | {s['ssim']:.3f} | {s['lpips_valid']:.4f} | {s['lpips_invalid']:.4f} | {s['flicker']:.4f} | "
                         f"{s['ms_p50']:.0f} | {s['ms_p99']:.0f} |")
        lines.append(f"\nMean fraction of geometrically valid pixels: {summaries[traj]['B0']['frac_valid']:.3f}\n"
                     if "B0" in summaries[traj] else "")
        eq += [f"## {traj}", "", "| steps | B1 LPIPS mean | B2 LPIPS mean | B2 / B1 | B1 within 0.126 | B2 within 0.126 | B1 within 0.063 | B2 within 0.063 |",
               "|---|---|---|---|---|---|---|---|"]
        for k in (2, 4, 6, 8):
            b1, b2 = summaries[traj].get(f"B1_k{k}"), summaries[traj].get(f"B2_N{k}")
            if b1 is None or b2 is None:
                eq.append(f"| {k} | not run | | | | | | |")
                continue
            eq.append(f"| {k} | {b1['lpips_mean']:.4f} | {b2['lpips_mean']:.4f} | {b2['lpips_mean'] / b1['lpips_mean']:.2f} | "
                      f"{b1['within_0.126']:.2f} | {b2['within_0.126']:.2f} | {b1['within_0.063']:.2f} | {b2['within_0.063']:.2f} |")
        if "B1_k4" in summaries[traj] and "B2_N4" in summaries[traj]:
            b1m = frames["B1_k4"]["lpips"].median()
            b2m = frames["B2_N4"]["lpips"].median()
            eq.append(f"\nGate 3 pass criterion 1 (PLAN.md), N = 4: median LPIPS B2 {b2m:.4f} vs B1 {b1m:.4f}, "
                      f"ratio {b2m / b1m:.2f} (pass needs <= 0.5).")
            fl_b0 = summaries[traj]["B0"]["flicker"]
            fl_b2 = summaries[traj]["B2_N4"]["flicker"]
            eq.append(f"Flicker (criterion 3, no worse than B0): B2 N=4 {fl_b2:.4f} vs B0 {fl_b0:.4f}.\n")
    (out / "gate3_table.md").write_text("\n".join(lines) + "\n")
    (out / "gate3_equal_steps.md").write_text("\n".join(eq) + "\n")
    (out / "gate3_summaries.json").write_text(json.dumps(summaries, indent=1, default=float))

    # Plots: small multiples, one panel per trajectory; one y axis per panel.
    for xkey, fname, xlabel in (("steps", "gate3_lpips_vs_steps.png", "denoising steps"),
                                ("ms_p50", "gate3_lpips_vs_time.png", "frame time, median (ms)")):
        fig, axes = plt.subplots(1, len(data), figsize=(4.2 * len(data), 3.6), sharey=True, facecolor=SURFACE)
        axes = np.atleast_1d(axes)
        for ax, (traj, _) in zip(axes, data):
            style(ax)
            s = summaries[traj]
            for prefix, color, label in (("B1_k", BLUE, "B1 from noise"), ("B2_N", ORANGE, "B2 warp start")):
                xs, ys = [], []
                for k in (2, 4, 6, 8):
                    m = s.get(f"{prefix}{k}")
                    if m:
                        xs.append(k if xkey == "steps" else m["ms_p50"])
                        ys.append(m["lpips_mean"])
                if xs:
                    ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6, label=label,
                            markeredgecolor=SURFACE, markeredgewidth=1.5)
                    ax.annotate(label.split(" ")[0], (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, 0),
                                fontsize=8, color=INK2, va="center")
            for name, color, label in (("B2_N4_unaligned", AQUA, "N=4 unaligned"), ("B2_N4_latent", YELLOW, "N=4 latent warp")):
                m = s.get(name)
                if m:
                    ax.plot([4 if xkey == "steps" else m["ms_p50"]], [m["lpips_mean"]], linestyle="none", marker="D",
                            markersize=7, color=color, label=label, markeredgecolor=SURFACE, markeredgewidth=1.5)
            if "B0" in s and xkey == "ms_p50":
                ax.axvline(s["B0"]["ms_p50"], color=INK2, linewidth=1, linestyle=":")
                ax.annotate("B0", (s["B0"]["ms_p50"], 0.0), textcoords="offset points", xytext=(3, 3), fontsize=8, color=INK2)
            ax.axhline(D_PRIMARY, color=INK2, linewidth=1, linestyle="--")
            ax.axhline(D_STRICT, color=INK2, linewidth=1, linestyle=":")
            ax.annotate("δ 0.126", (ax.get_xlim()[0], D_PRIMARY), textcoords="offset points", xytext=(2, 3), fontsize=7, color=INK2)
            ax.annotate("δ 0.063", (ax.get_xlim()[0], D_STRICT), textcoords="offset points", xytext=(2, 3), fontsize=7, color=INK2)
            ax.set_title(traj.replace("_", " "), fontsize=10, color=INK, loc="left")
            ax.set_xlabel(xlabel, fontsize=9, color=INK2)
        axes[0].set_ylabel("LPIPS vs B0 (mean over frames)", fontsize=9, color=INK2)
        axes[0].set_ylim(bottom=0)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8)
        fig.text(0.01, 0.01, "PROVISIONAL, overnight run 2026-11-12. Bistro interior, Hillside, fp16.", fontsize=7, color=INK2)
        fig.tight_layout(rect=(0, 0.03, 1, 0.9))
        fig.savefig(out / fname, dpi=130, facecolor=SURFACE)
        plt.close(fig)

    # Contact sheet: rows = B0, B1 k=4, B2 N=4; columns = frames 0, 50, 100, 149; one block per trajectory.
    blocks = []
    for (traj, _), r in zip(data, runs):
        rows = []
        for m in ("B0", "B1_k4", "B2_N4"):
            tiles = []
            for t in (0, 50, 100, 149):
                p = r / "frames" / ("frame0_shared.png" if t == 0 else f"{m}_{t:04d}.png")
                tiles.append(np.asarray(Image.open(p).convert("RGB")) if p.exists() else np.full((512, 512, 3), 128, np.uint8))
            rows.append(np.concatenate(tiles, axis=1))
        blocks.append(np.concatenate(rows, axis=0))
        blocks.append(np.full((16, blocks[-1].shape[1], 3), 255, np.uint8))
    sheet = Image.fromarray(np.concatenate(blocks[:-1], axis=0))
    sheet.thumbnail((2048, 4096))
    sheet.save(out / "gate3_contact.png", optimize=True)
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()

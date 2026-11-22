"""Convert a raw Blender export (scripts/blender_export_gbuffer.py) into the sequence format of
docs/INTERFACES.md v1:

  python scripts/export_sequence_pack.py <raw_dir> <out_dir> --scene <scene> --trajectory <traj> \
      [--set convention.depth_far=400]

Checks, per frame, that unprojecting every covered pixel with the OpenCV intrinsics, the OpenCV pose
and the depth reproduces Cycles' world position pass (max and p99.9 error printed and stored).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from wpr import runlog
from wpr.raster import camera as cam
from wpr.raster import gbuffer_io as gio

GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def save_png(t: torch.Tensor, path: Path):
    """(C, H, W) in [0, 1] -> 8 bit PNG (RGB or L)."""
    a = (t.clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    img = Image.fromarray(a[0]) if a.shape[0] == 1 else Image.fromarray(a.transpose(1, 2, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--trajectory", required=True)
    ap.add_argument("--set", action="append", default=[], help="FDConvention overrides, e.g. convention.depth_far=400")
    args = ap.parse_args()

    conv_kw = {}
    for ov in args.set:
        k, v = ov.split("=", 1)
        conv_kw[k.removeprefix("convention.")] = yaml.safe_load(v)
    conv = gio.FDConvention(**conv_kw)

    raw = Path(args.raw_dir)
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty; refusing to overwrite")
    meta = gio.load_blender_meta(str(raw))
    w, h = meta["width"], meta["height"]
    k = cam.intrinsics(w, h, meta["fov_y_deg"])  # pinhole; identical in OpenGL and OpenCV pixel conventions
    w2c_gl = np.asarray(meta["w2c"], dtype=np.float64)
    w2c_cv = GL_TO_CV[None] @ w2c_gl
    n = len(w2c_cv)

    for sub in ("depth", "normal", "basecolor", "roughness", "metallic", "reference"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    np.save(out / "poses.npy", w2c_cv)
    (out / "intrinsics.json").write_text(json.dumps({
        "fx": k[0, 0], "fy": k[1, 1], "cx": k[0, 2], "cy": k[1, 2], "width": w, "height": h,
        "near": 0.05, "far": 1000.0}, indent=1))

    # Same exposure rule as the experiments: median luminance of frame 0 -> 0.18.
    errs = []
    exposure = None
    for i in range(n):
        f = gio.load_blender_frame(str(raw), i, meta, with_position=True)
        hit = f["hit"].numpy()
        depth = np.where(hit, f["depth"].numpy(), 0.0).astype(np.float32)
        normal = (f["normal"].numpy() * hit[..., None]).transpose(2, 0, 1).astype(np.float32)
        base = (f["basecolor"].numpy().clip(0, 1) * hit[..., None]).transpose(2, 0, 1).astype(np.float32)
        np.save(out / "depth" / f"{i:05d}.npy", depth)
        np.save(out / "normal" / f"{i:05d}.npy", normal)
        np.save(out / "basecolor" / f"{i:05d}.npy", base)
        np.save(out / "roughness" / f"{i:05d}.npy", (f["roughness"].numpy() * hit).astype(np.float32))
        np.save(out / "metallic" / f"{i:05d}.npy", (f["metallic"].numpy() * hit).astype(np.float32))
        if i == 0 and "final" in f:
            fin = f["final"].numpy()
            np.save(out / "reference" / "00000.npy", fin.transpose(2, 0, 1).astype(np.float32))
            lum = fin @ np.array([0.2126, 0.7152, 0.0722])
            exposure = float(0.18 / max(np.median(lum), 1e-6))

        # FrameDiffuser PNGs.
        ch = gio.to_fd_channels(f, conv)
        save_png(ch["basecolor"], out / "fd" / "BaseColor" / f"BaseColor_{i:04d}.png")
        save_png(ch["normals"], out / "fd" / "Normals" / f"Normals_{i:04d}.png")
        save_png(ch["depth"], out / "fd" / "Depth" / f"Depth_{i:04d}.png")
        save_png(ch["roughness"], out / "fd" / "Roughness" / f"Roughness_{i:04d}.png")
        save_png(ch["metallic"], out / "fd" / "Metallic" / f"Metallic_{i:04d}.png")

        # Geometry check in the OpenCV convention: x_world = R^T (Z K^-1 [u+0.5, v+0.5, 1] - t).
        vv, uu = np.nonzero(hit)
        z = depth[vv, uu]
        x = (uu + 0.5 - k[0, 2]) / k[0, 0] * z
        y = (vv + 0.5 - k[1, 2]) / k[1, 1] * z
        pc = np.stack([x, y, z], 1)
        r, t = w2c_cv[i][:3, :3], w2c_cv[i][:3, 3]
        pw = (pc - t) @ r
        e = np.linalg.norm(pw - f["position"].numpy()[vv, uu], axis=1) / np.maximum(z, 1e-6)
        if len(e):  # a frame with no geometry at all (open sky) has nothing to check
            errs.append((float(e.max()), float(np.percentile(e, 99.9))))
        else:
            print(f"frame {i}: no hit pixels (all sky), unprojection check skipped", flush=True)
        if i % 25 == 0 and len(e):
            print(f"frame {i}/{n}: unprojection rel err max {e.max():.2e} p99.9 {np.percentile(e, 99.9):.2e}", flush=True)

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    pack_meta = {
        "interfaces_version": 1,
        "scene": args.scene,
        "trajectory": args.trajectory,
        "frames": n,
        "source": {"exporter": "blender_export_gbuffer.py", "raw_dir": os.path.relpath(raw, runlog.REPO),
                   "blender_version": meta.get("blender_version"), "asset": meta.get("gltf_rel", "see SOURCE.json"),
                   "git_commit": runlog.git_commit()},
        "fd_convention": conv.__dict__,
        "reference_exposure": exposure,
        "reference_note": "linear lit Cycles render of frame 0; stand-in for FrameDiffuser's frame 0, not ground truth",
        "unprojection_check": {"max_rel_err": max(e[0] for e in errs), "max_p999_rel_err": max(e[1] for e in errs), "frames_checked": len(errs)},
        "bytes": size,
    }
    (out / "meta.json").write_text(json.dumps(pack_meta, indent=1))
    print(json.dumps(pack_meta["unprojection_check"]), f"size {size / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()

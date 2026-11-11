"""Debug helper: contact sheet of one raw Blender frame, plus consistency checks.

  python scripts/exr_preview.py <raw_dir> <frame_idx> out.png

Sheet columns: base colour (sRGB), normals (FD convention), depth (FD convention), roughness,
metallic, lit reference (if present).
Checks printed: Cycles depth pass versus planar depth recomputed from the position pass and the
pose (verifies both the depth definition and the glTF<->Blender frame conversion).
"""

import sys

import numpy as np
import torch
from PIL import Image

from wpr.raster import gbuffer_io as gio


def main():
    d, idx, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    meta = gio.load_blender_meta(d)
    f = gio.load_blender_frame(d, idx, meta, with_position=True)
    hit = f["hit"]
    depth = f["depth"]
    print(f"hit fraction {hit.float().mean():.4f}  depth on hits [{depth[hit].min():.3f}, {depth[hit].max():.3f}] m")

    w2c = f["w2c"].float()
    pc = f["position"] @ w2c[:3, :3].T + w2c[:3, 3]
    planar = -pc[..., 2]
    radial = pc.norm(dim=-1)
    rel_planar = ((planar - depth).abs() / depth.clamp(min=1e-6))[hit]
    rel_radial = ((radial - depth).abs() / depth.clamp(min=1e-6))[hit]
    print(f"depth pass vs planar -z_cam: median rel err {rel_planar.median():.2e}, max {rel_planar.max():.2e}")
    print(f"depth pass vs radial distance: median rel err {rel_radial.median():.2e}")
    nlen = f["normal"].norm(dim=-1)[hit]
    print(f"normal length on hits: [{nlen.min():.4f}, {nlen.max():.4f}]")
    print(f"roughness mean {f['roughness'][hit].mean():.3f}  metallic mean {f['metallic'][hit].mean():.3f}")

    ch = gio.to_fd_channels(f, gio.FDConvention())
    tiles = [ch["basecolor"], ch["normals"], ch["depth"].expand(3, -1, -1), ch["roughness"].expand(3, -1, -1),
             ch["metallic"].expand(3, -1, -1)]
    if "final" in f:
        tiles.append(gio.linear_to_srgb(f["final"]).permute(2, 0, 1))
    sheet = torch.cat(tiles, dim=2).permute(1, 2, 0).clamp(0, 1).numpy()
    Image.fromarray((sheet * 255).astype(np.uint8)).save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()

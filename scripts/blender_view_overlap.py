"""Overlap of what two fast_turn trajectories see (runs inside Blender), by ray casting.

  blender --background --python scripts/blender_view_overlap.py -- --scene X.fbx --views views.json --ref-eye x y z
      --ref-forward x y z --out overlap.json [--voxel 2.0] [--every 5]

For each candidate view in views.json and for the reference view, casts a 16x16 grid of rays through every
`every`-th frame of the fast_turn trajectory (150 frames, 60 degree vertical fov, square), collects the world
voxels (size --voxel metres) that the rays hit, and reports for each candidate: the fraction of its hit voxels
that the reference also hits (overlap_fraction), and the fraction of the reference's voxels the candidate hits.
"""
import argparse
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from wpr.raster import camera as cam  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--views", required=True)
    ap.add_argument("--ref-eye", type=float, nargs=3, required=True)
    ap.add_argument("--ref-forward", type=float, nargs=3, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voxel", type=float, default=2.0)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--n-frames", type=int, default=150)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=os.path.abspath(a.scene))
    dg = bpy.context.evaluated_depsgraph_get()
    sc = bpy.context.scene
    t = np.tan(np.deg2rad(30.0))
    g = np.linspace(-1 + 1 / 16, 1 - 1 / 16, 16)

    def voxels(eye, fwd):
        w2c = cam.trajectory("fast_turn", eye=eye, forward=fwd, n_frames=a.n_frames)
        vs = set()
        for i in range(0, a.n_frames, a.every):
            c2w = np.linalg.inv(w2c[i])
            for u in g:
                for v in g:
                    d = c2w[:3, :3] @ np.array([u * t, v * t, -1.0])  # OpenGL camera: looks down -Z
                    d /= np.linalg.norm(d)
                    o = Vector((eye[0], -eye[2], eye[1]))
                    dd = Vector((d[0], -d[2], d[1]))
                    ok, loc, *_ = sc.ray_cast(dg, o, dd, distance=150.0)
                    if ok:
                        vs.add((int(loc.x // a.voxel), int(loc.y // a.voxel), int(loc.z // a.voxel)))
        return vs

    ref = voxels(a.ref_eye, a.ref_forward)
    res = []
    for v in json.load(open(a.views))["views"]:
        c = voxels(v["eye"], v["forward"])
        inter = len(c & ref)
        res.append({"eye": v["eye"], "forward": v["forward"], "voxels": len(c), "overlap_fraction": inter / len(c),
                    "ref_covered_fraction": inter / len(ref)})
        print(f"[overlap] eye {[round(x, 2) for x in v['eye']]} fwd {[round(x, 2) for x in v['forward']]} "
              f"overlap {inter / len(c):.3f} ref_covered {inter / len(ref):.3f}", flush=True)
    json.dump({"voxel_m": a.voxel, "every": a.every, "ref_voxels": len(ref), "candidates": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

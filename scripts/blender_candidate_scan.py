"""Candidate viewpoints for the final replication (runs inside Blender, geometry only: ray casts, no rendering).

  blender --background --python scripts/blender_candidate_scan.py -- --scene X.fbx --out scan.json
        --avoid x y z [--avoid ...] [--step 8] [--min-dist 25] [--n 3]

Rule fixed in docs/SESSION_LOG.md ("FINAL replication attempt: PREREGISTRATION"): street level spots on a grid, at least
min-dist from every --avoid eye and from each other, forward = longest free direction of 16; the 150 frame fast_turn is
simulated on every 3rd frame with a 16 x 16 ray grid (60 degree vertical fov): sky frame = no ray hits; depth edge proxy =
fraction of adjacent ray pairs with |d1-d2| > 0.05 min(d1,d2) (a miss counts as 400 m). Keep spots with <= 1 sky frame of 50,
rank by mean edge proxy, greedy spacing. Outputs the ranked list.
"""
import argparse
import json
import math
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
    ap.add_argument("--out", required=True)
    ap.add_argument("--avoid", type=float, nargs=3, action="append", default=[])
    ap.add_argument("--step", type=float, default=8.0)
    ap.add_argument("--min-dist", type=float, default=25.0)
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=os.path.abspath(a.scene))
    dg = bpy.context.evaluated_depsgraph_get()
    sc = bpy.context.scene
    lo, hi = Vector((1e30,) * 3), Vector((-1e30,) * 3)
    for ob in sc.objects:
        if ob.type == "MESH":
            for c in ob.bound_box:
                p = ob.matrix_world @ Vector(c)
                for i in range(3):
                    lo[i], hi[i] = min(lo[i], p[i]), max(hi[i], p[i])

    def cast(o, d, dist=1e4):
        ok, loc, nrm, *_ = sc.ray_cast(dg, o, d, distance=dist)
        return ok, loc, nrm

    cands = []
    x = lo.x
    while x <= hi.x:
        y = lo.y
        while y <= hi.y:
            ok, loc, nrm = cast(Vector((x, y, hi.z + 1)), Vector((0, 0, -1)))
            if ok and nrm.z > 0.9:
                eye = loc + Vector((0, 0, 1.7))
                if not cast(eye, Vector((0, 0, 1)), 200)[0]:
                    best = (0.0, None)
                    for k in range(16):
                        ang = 2 * math.pi * k / 16
                        d = Vector((math.cos(ang), math.sin(ang), 0))
                        hit, hl, _ = cast(eye, d, 80)
                        free = (hl - eye).length if hit else 80.0
                        if free > best[0]:
                            best = (free, d)
                    if best[0] >= 5:
                        cands.append((eye.copy(), best[1]))
            y += a.step
        x += a.step
    gz = sorted(c[0].z - 1.7 for c in cands)
    street = gz[max(0, int(0.05 * len(gz)) - 1)] + 1.5
    cands = [c for c in cands if c[0].z - 1.7 <= street]
    print(f"[scan] {len(cands)} street level spots (z <= {street:.2f})", flush=True)
    to_gltf = lambda v: [v.x, v.z, -v.y]  # noqa: E731
    avoid = [np.array(p) for p in a.avoid]
    t = np.tan(np.deg2rad(30.0))
    g = np.linspace(-1 + 1 / 16, 1 - 1 / 16, 16)
    res = []
    for eye, fwd in cands:
        e, f = to_gltf(eye), to_gltf(fwd)
        if any(np.linalg.norm(np.array(e) - p) < a.min_dist for p in avoid):
            continue
        w2c = cam.trajectory("fast_turn", eye=e, forward=f, n_frames=150)
        sky, edges = 0, []
        for i in range(0, 150, 3):
            c2w = np.linalg.inv(w2c[i])
            d = np.full((16, 16), 400.0)
            hits = 0
            for iu, u in enumerate(g):
                for iv, v in enumerate(g):
                    dr = c2w[:3, :3] @ np.array([u * t, v * t, -1.0])
                    dr /= np.linalg.norm(dr)
                    ok, loc, *_ = sc.ray_cast(dg, eye, Vector((dr[0], -dr[2], dr[1])), distance=400.0)
                    if ok:
                        d[iv, iu] = (loc - eye).length
                        hits += 1
            if hits == 0:
                sky += 1
            dx = np.abs(np.diff(d, axis=1)) / np.minimum(d[:, 1:], d[:, :-1])
            dy = np.abs(np.diff(d, axis=0)) / np.minimum(d[1:], d[:-1])
            edges.append(float(((dx > 0.05).sum() + (dy > 0.05).sum()) / (dx.size + dy.size)))
        res.append({"eye": e, "forward": f, "sky_frames_of_50": sky, "edge_proxy_mean": float(np.mean(edges)),
                    "edge_proxy_p90": float(np.percentile(edges, 90))})
    print(f"[scan] scanned {len(res)} spots", flush=True)
    ok_spots = sorted((r for r in res if r["sky_frames_of_50"] <= 1), key=lambda r: -r["edge_proxy_mean"])
    picked = []
    for r in ok_spots:
        if all(np.linalg.norm(np.array(r["eye"]) - np.array(p["eye"])) >= a.min_dist for p in picked):
            picked.append(r)
        if len(picked) == a.n:
            break
    for i, r in enumerate(picked):
        print(f"[scan] C{i + 1}: eye {[round(v, 3) for v in r['eye']]} forward {[round(v, 4) for v in r['forward']]} "
              f"sky {r['sky_frames_of_50']}/50 edge proxy {r['edge_proxy_mean']:.3f}", flush=True)
    json.dump({"rule": "see docs/SESSION_LOG.md FINAL replication PREREGISTRATION", "n_scanned": len(res),
               "n_pass_sky": len(ok_spots), "picked": picked, "all": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

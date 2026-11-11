"""Pick street level viewpoints in an outdoor scene by ray casting (runs inside Blender).

  blender --background --python scripts/blender_pick_views.py -- --scene X.fbx --out views.json [--n 4]

A candidate spot has ground below (hit with an upward facing normal) and open sky above. The eye is
1.7 m above the ground; the view direction is the horizontal direction (of 16) with the longest free
distance, capped at 80 m. Spots are spread out greedily (at least 15 m apart). Coordinates in the
output are in our world frame (glTF style, +Y up) as world-to-camera OpenGL poses, same as make_poses.py.
"""

import argparse
import json
import math
import os
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--step", type=float, default=4.0)
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=os.path.abspath(args.scene))
    dg = bpy.context.evaluated_depsgraph_get()
    sc = bpy.context.scene

    lo = Vector((1e30,) * 3)
    hi = Vector((-1e30,) * 3)
    for ob in sc.objects:
        if ob.type == "MESH":
            for c in ob.bound_box:
                p = ob.matrix_world @ Vector(c)
                for i in range(3):
                    lo[i] = min(lo[i], p[i])
                    hi[i] = max(hi[i], p[i])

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
                up_hit, *_ = cast(eye, Vector((0, 0, 1)), 200)
                if not up_hit:
                    best = (0.0, None)
                    for k in range(16):
                        a = 2 * math.pi * k / 16
                        d = Vector((math.cos(a), math.sin(a), 0))
                        hit, hl, _ = cast(eye, d, 80)
                        free = (hl - eye).length if hit else 80.0
                        if free > best[0]:
                            best = (free, d)
                    if best[0] >= 20:
                        cands.append((best[0], eye.copy(), best[1]))
            y += args.step
        x += args.step
    # Street level only: roofs also have an upward normal and open sky. Keep spots whose ground is within
    # 1.5 m of the 5th percentile of all ground heights.
    if cands:
        gz = sorted(c[1].z - 1.7 for c in cands)
        street = gz[max(0, int(0.05 * len(gz)) - 1)] + 1.5
        cands = [c for c in cands if c[1].z - 1.7 <= street]
        print(f"[views] street level threshold z <= {street:.2f} m (Blender frame), {len(cands)} spots remain")
    cands.sort(key=lambda c: -c[0])
    picked = []
    for c in cands:
        if all((c[1] - p[1]).length >= 15 for p in picked):
            picked.append(c)
        if len(picked) == args.n:
            break
    print(f"[views] {len(cands)} candidate spots, picked {len(picked)}")

    from wpr.raster import camera as cam  # numpy only

    to_gltf = lambda v: [v.x, v.z, -v.y]  # noqa: E731  Blender (Z up) -> our world (Y up)
    views, w2c = [], []
    for free, eye, d in picked:
        e, f = to_gltf(eye), to_gltf(d)
        views.append({"eye": e, "forward": f, "free_distance_m": free})
        w2c.append(cam.trajectory("static", eye=e, forward=f, n_frames=1)[0].tolist())
        print(f"[views] eye {[round(v, 2) for v in e]} forward {[round(v, 2) for v in f]} free {free:.0f} m")
    with open(args.out, "w") as fh:
        json.dump({"trajectory": "views", "width": 512, "height": 512, "fov_y_deg": 60.0, "w2c": w2c, "views": views}, fh)


if __name__ == "__main__":
    main()

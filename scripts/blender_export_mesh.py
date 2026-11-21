"""DRAFT: dump a Blender scene as a triangle soup for the CUDA rasterizer draft (kernels/raster.cu).

  ~/blender/blender --background --python scripts/blender_export_mesh.py -- --fbx <file.fbx> --out <mesh.npz>

Output npz (glTF frame, +Y up, the frame of the sequence packs; Blender (x, y, z) -> (x, z, -y)):
  pos      float32 [T, 3, 3]  world positions of the 3 corners of each triangle
  nrm      float32 [T, 3, 3]  world shading normals at the corners (smooth or flat as Blender says; NO normal map)
  uv       float32 [T, 3, 2]
  mat      int32   [T]        global material id
  mat_color float32 [M, 3]    linear mean base colour of the material: Principled Base Color value, or the mean of its
                              base colour image (downscaled to 32x32, sRGB -> linear). A constant per material: textures are NOT sampled.
Runs on Blender CPU. Triangles of every mesh object in the scene, modifiers applied.
"""
import argparse
import sys

import bpy
import numpy as np

SKIP_IMG = {}


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def material_color(mat):
    if mat is None or not mat.use_nodes:
        return np.array([0.8, 0.8, 0.8], np.float32)
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return np.array([0.8, 0.8, 0.8], np.float32)
    sock = bsdf.inputs["Base Color"]
    if sock.is_linked:
        node = sock.links[0].from_node
        # follow a Mix/Hue node chain to the first image texture
        stack = [node]
        img = None
        while stack:
            n = stack.pop()
            if n.type == "TEX_IMAGE" and n.image is not None:
                img = n.image
                break
            stack += [i.links[0].from_node for i in n.inputs if i.is_linked]
        if img is not None:
            if img.name not in SKIP_IMG:
                try:
                    img.scale(32, 32)
                    px = np.empty(32 * 32 * 4, np.float32)
                    img.pixels.foreach_get(px)
                    rgb = px.reshape(-1, 4)[:, :3]
                    if img.colorspace_settings.name == "sRGB" and img.is_float is False:
                        rgb = srgb_to_lin(rgb)
                    SKIP_IMG[img.name] = rgb.mean(0).astype(np.float32)
                except Exception as e:  # noqa: BLE001
                    print("[warn] image", img.name, e)
                    SKIP_IMG[img.name] = np.array([0.5, 0.5, 0.5], np.float32)
            return SKIP_IMG[img.name]
    return np.array(sock.default_value[:3], np.float32)


NMAPS = []      # uint8 [R,R,3] tangent space normal maps (green flipped like the Bistro fixup in blender_export_gbuffer.py)
NMAP_BY_IMG = {}
import os
NMAP_RES = int(os.environ.get("WPR_NMAP_RES", "512"))


def normal_map_id(mat):
    """Index of the material's normal map (Principled Normal <- Normal Map <- image texture), or -1."""
    if mat is None or not mat.use_nodes:
        return -1
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None or not bsdf.inputs["Normal"].is_linked:
        return -1
    nm = bsdf.inputs["Normal"].links[0].from_node
    if nm.type != "NORMAL_MAP" or not nm.inputs["Color"].is_linked:
        return -1
    tex = nm.inputs["Color"].links[0].from_node
    if tex.type != "TEX_IMAGE" or tex.image is None:
        return -1
    img = tex.image
    if img.name not in NMAP_BY_IMG:
        try:
            img.colorspace_settings.name = "Non-Color"
            img.scale(NMAP_RES, NMAP_RES)
            px = np.empty(NMAP_RES * NMAP_RES * 4, np.float32)
            img.pixels.foreach_get(px)
            a = px.reshape(NMAP_RES, NMAP_RES, 4)[:, :, :3].copy()
            a[:, :, 1] = 1.0 - a[:, :, 1]  # DirectX -> OpenGL, the same flip the gbuffer export applies
            NMAP_BY_IMG[img.name] = len(NMAPS)
            NMAPS.append(np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8))
        except Exception as e:  # noqa: BLE001
            print("[warn] normal map", img.name, e)
            NMAP_BY_IMG[img.name] = -1
    return NMAP_BY_IMG[img.name]


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--fbx", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=args.fbx)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    pos_all, nrm_all, uv_all, mat_all, colors, mat_nmap = [], [], [], [], [], []
    mat_index = {}
    for ob in bpy.context.scene.objects:
        if ob.type != "MESH":
            continue
        eo = ob.evaluated_get(dg)
        me = eo.to_mesh()
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        if nt == 0:
            eo.to_mesh_clear()
            continue
        co = np.empty(len(me.vertices) * 3, np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        tv = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tv)
        tl = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("loops", tl)
        tm = np.empty(nt, np.int32)
        me.loop_triangles.foreach_get("material_index", tm)
        cn = np.empty(len(me.loops) * 3, np.float32)
        me.corner_normals.foreach_get("vector", cn)
        cn = cn.reshape(-1, 3)
        if me.uv_layers.active is not None:
            uvs = np.empty(len(me.loops) * 2, np.float32)
            me.uv_layers.active.data.foreach_get("uv", uvs)
            uvs = uvs.reshape(-1, 2)[tl]
        else:
            uvs = np.zeros((nt * 3, 2), np.float32)
        M = np.array(ob.matrix_world, np.float64)
        P = co[tv] @ M[:3, :3].T + M[:3, 3]
        N = cn[tl].astype(np.float64) @ np.linalg.inv(M[:3, :3])  # inverse transpose applied to row vectors
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        # Blender (Z up) -> glTF frame (Y up): (x, y, z) -> (x, z, -y)
        conv = lambda a: np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1)  # noqa: E731
        pos_all.append(conv(P).reshape(nt, 3, 3).astype(np.float32))
        nrm_all.append(conv(N).reshape(nt, 3, 3).astype(np.float32))
        uv_all.append(uvs.reshape(nt, 3, 2))
        slots = [s.material for s in ob.material_slots] or [None]
        gid = []
        for m in slots:
            key = m.name if m is not None else "<none>"
            if key not in mat_index:
                mat_index[key] = len(colors)
                colors.append(material_color(m))
                mat_nmap.append(normal_map_id(m))
            gid.append(mat_index[key])
        mat_all.append(np.array(gid, np.int32)[np.clip(tm, 0, len(gid) - 1)])
        eo.to_mesh_clear()
    out = dict(pos=np.concatenate(pos_all), nrm=np.concatenate(nrm_all), uv=np.concatenate(uv_all),
               mat=np.concatenate(mat_all), mat_color=np.stack(colors), mat_nmap=np.array(mat_nmap, np.int32),
               nmap=np.stack(NMAPS) if NMAPS else np.zeros((0, NMAP_RES, NMAP_RES, 3), np.uint8))
    np.savez(args.out, **out)
    print("[info] triangles", len(out["mat"]), "materials", len(colors), "normal maps", len(NMAPS),
          "bounds", out["pos"].reshape(-1, 3).min(0), out["pos"].reshape(-1, 3).max(0))


main()

"""Render raw float G-buffers (and a lit reference image) of a glTF scene with Blender Cycles.

Runs inside Blender:
  blender --background --python scripts/blender_export_gbuffer.py -- \
      --gltf data/assets/Sponza/glTF/Sponza.gltf --poses poses.json --out data/gbuffers/raw/<name>

Outputs, per frame NNNN (all 32 bit float EXR, linear, no colour management):
  depth_NNNN.exr      Cycles Z pass (camera space planar depth, metres); 1e10 where nothing is hit
  position_NNNN.exr   world position in the BLENDER frame (Z up)
  normal_NNNN.exr     world space shading normal in the BLENDER frame
  basecolor_NNNN.exr  linear base colour (the value wired into Principled "Base Color")
  roughness_NNNN.exr, metallic_NNNN.exr
  final_NNNN.exr      lit Cycles render, linear scene referred (only with --final-samples > 0)
and meta.json with the poses and frame conventions.

G-buffer passes are rendered with 1 sample through the pixel centre (box filter, width 0.01) so that
they are not blended across edges. The lit image is rendered separately with many samples.

With --info the script only prints the scene bounding box (glTF frame) and exits.
"""

import argparse
import json
import os
import sys

import bpy
from mathutils import Matrix, Vector

# glTF (+Y up) -> Blender (+Z up), as applied by Blender's glTF importer: (x, y, z) -> (x, -z, y).
GLTF_TO_BLENDER = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--gltf", required=True, help="scene file: .gltf/.glb or .fbx")
    ap.add_argument("--material-fixup", choices=["none", "bistro"], default="none",
                    help="bistro: map the _Specular texture (R occlusion, G roughness, B metalness) and "
                         "flip the green channel of DirectX normal maps")
    ap.add_argument("--poses")
    ap.add_argument("--out")
    ap.add_argument("--info", action="store_true")
    ap.add_argument("--final-samples", type=int, default=64)
    ap.add_argument("--device", default="CPU", choices=["CPU", "OPTIX", "CUDA"])
    ap.add_argument("--sun-strength", type=float, default=4.0)
    ap.add_argument("--world-strength", type=float, default=1.0)
    ap.add_argument("--frames", type=int, default=None, help="render only the first N poses")
    ap.add_argument("--start", type=int, default=0, help="first pose index to render (chunked renders)")
    ap.add_argument("--stop", type=int, default=None, help="one past the last pose index to render (chunked renders); meta.json is written only when the range reaches the last pose")
    ap.add_argument("--final-first-only", action="store_true",
                    help="render the lit reference only for frame 0 (the frame 0 stand-in)")
    return ap.parse_args(argv)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def scene_bounds_gltf():
    lo = Vector((1e30, 1e30, 1e30))
    hi = Vector((-1e30, -1e30, -1e30))
    to_gltf = GLTF_TO_BLENDER.inverted()
    for ob in bpy.context.scene.objects:
        if ob.type != "MESH":
            continue
        for corner in ob.bound_box:
            p = to_gltf @ (ob.matrix_world @ Vector(corner))
            for i in range(3):
                lo[i] = min(lo[i], p[i])
                hi[i] = max(hi[i], p[i])
    return list(lo), list(hi)


def import_scene(path):
    path = os.path.abspath(path)
    if path.lower().endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        bpy.ops.import_scene.gltf(filepath=path)


def fixup_bistro_materials():
    """Bistro (README.txt): Specular texture = R occlusion, G roughness, B metalness; normals are DirectX."""
    n_spec = n_norm = 0
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        for link in list(nt.links):
            fn = link.from_node
            if fn.type != "TEX_IMAGE" or fn.image is None:
                continue
            name = fn.image.name.lower()
            if "_specular" in name and link.to_node == bsdf:
                fn.image.colorspace_settings.name = "Non-Color"
                nt.links.remove(link)
                sep = nt.nodes.new("ShaderNodeSeparateColor")
                nt.links.new(fn.outputs["Color"], sep.inputs["Color"])
                nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
                nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
                bsdf.inputs["Specular IOR Level"].default_value = 0.5
                n_spec += 1
            elif "_normal" in name and link.to_node.type == "NORMAL_MAP":
                fn.image.colorspace_settings.name = "Non-Color"
                to_sock = link.to_socket
                nt.links.remove(link)
                sep = nt.nodes.new("ShaderNodeSeparateColor")
                inv = nt.nodes.new("ShaderNodeMath")
                inv.operation = "SUBTRACT"
                inv.inputs[0].default_value = 1.0
                comb = nt.nodes.new("ShaderNodeCombineColor")
                nt.links.new(fn.outputs["Color"], sep.inputs["Color"])
                nt.links.new(sep.outputs["Red"], comb.inputs["Red"])
                nt.links.new(sep.outputs["Green"], inv.inputs[1])
                nt.links.new(inv.outputs["Value"], comb.inputs["Green"])
                nt.links.new(sep.outputs["Blue"], comb.inputs["Blue"])
                nt.links.new(comb.outputs["Color"], to_sock)
                n_norm += 1
    missing = [i.name for i in bpy.data.images if i.source == "FILE" and not i.has_data and i.size[0] == 0]
    print(f"[info] bistro fixup: {n_spec} specular maps remapped, {n_norm} normal maps flipped; "
          f"{len(missing)} images without pixel data")


def add_aov_outputs():
    """Wire Base Color / Roughness / Metallic of every Principled BSDF into AOV output nodes."""
    wanted = [("Base Color", "BaseColor", "Color"), ("Roughness", "Roughness", "Value"), ("Metallic", "Metallic", "Value")]
    n_done = 0
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            print(f"[warn] material {mat.name} has no Principled BSDF")
            continue
        for sock_name, aov_name, aov_input in wanted:
            sock = bsdf.inputs[sock_name]
            node = nt.nodes.new("ShaderNodeOutputAOV")
            node.aov_name = aov_name
            if sock.is_linked:
                nt.links.new(sock.links[0].from_socket, node.inputs[aov_input])
            elif aov_input == "Color":
                node.inputs["Color"].default_value = sock.default_value
            else:
                node.inputs["Value"].default_value = sock.default_value
        n_done += 1
    return n_done


def setup_render(scene, width, height, device):
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.cycles.use_adaptive_sampling = False
    scene.view_settings.view_transform = "Standard"

    if device != "CPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = device
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == device
        scene.cycles.device = "GPU"
        print("[info] cycles devices:", [(d.name, d.type, d.use) for d in prefs.devices])
    else:
        scene.cycles.device = "CPU"

    vl = scene.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_normal = True
    vl.use_pass_position = True
    for name, typ in [("BaseColor", "COLOR"), ("Roughness", "VALUE"), ("Metallic", "VALUE")]:
        aov = vl.aovs.add()
        aov.name = name
        aov.type = typ


def setup_compositor(scene, out_dir):
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    fo = nt.nodes.new("CompositorNodeOutputFile")
    fo.base_path = out_dir
    fo.format.file_format = "OPEN_EXR"
    fo.format.color_depth = "32"
    fo.format.color_mode = "RGB"
    fo.format.exr_codec = "ZIP"
    fo.file_slots.clear()
    for slot, sock in [
        ("depth_", "Depth"),
        ("position_", "Position"),
        ("normal_", "Normal"),
        ("basecolor_", "BaseColor"),
        ("roughness_", "Roughness"),
        ("metallic_", "Metallic"),
    ]:
        fo.file_slots.new(slot)
        nt.links.new(rl.outputs[sock], fo.inputs[slot])


def add_lighting(scene, sun_strength, world_strength):
    sun_data = bpy.data.lights.new("Sun", type="SUN")
    sun_data.energy = sun_strength
    sun_data.angle = 0.02
    sun = bpy.data.objects.new("Sun", sun_data)
    scene.collection.objects.link(sun)
    sun.rotation_euler = (0.5, 0.15, 0.6)

    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.55, 0.70, 1.0, 1.0)
    bg.inputs["Strength"].default_value = world_strength


def main():
    args = parse_args()
    reset_scene()
    import_scene(args.gltf)
    if args.material_fixup == "bistro":
        fixup_bistro_materials()
    scene = bpy.context.scene
    bpy.context.view_layer.update()

    lo, hi = scene_bounds_gltf()
    print(f"[info] scene bounds (glTF frame): min={lo} max={hi}")
    if args.info:
        return

    with open(args.poses) as f:
        poses = json.load(f)
    width, height = poses["width"], poses["height"]
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    n_mats = add_aov_outputs()
    print(f"[info] AOV outputs added to {n_mats} materials")
    setup_render(scene, width, height, args.device)
    add_lighting(scene, args.sun_strength, args.world_strength)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle_y = poses["fov_y_deg"] * 3.141592653589793 / 180.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 1000.0
    cam_ob = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_ob)
    scene.camera = cam_ob

    w2c_list = poses["w2c"][: args.frames] if args.frames else poses["w2c"]
    stop = args.stop if args.stop is not None else len(w2c_list)
    for i, w2c in enumerate(w2c_list):
        if i < args.start or i >= stop:
            continue
        c2w_gltf = Matrix(w2c).inverted()
        cam_ob.matrix_world = GLTF_TO_BLENDER @ c2w_gltf
        scene.frame_set(i)

        # Pass A: G-buffer, one sample through the pixel centre.
        setup_compositor(scene, out_dir)
        scene.use_nodes = True
        scene.cycles.samples = 1
        scene.cycles.use_denoising = False
        scene.cycles.pixel_filter_type = "BOX"
        scene.cycles.filter_width = 0.01
        scene.render.filepath = os.path.join(out_dir, "_unused_")
        bpy.ops.render.render(write_still=False)

        # Pass B: lit reference image.
        if args.final_samples > 0 and (i == 0 or not args.final_first_only):
            scene.use_nodes = False
            scene.cycles.samples = args.final_samples
            scene.cycles.use_denoising = True
            scene.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
            scene.cycles.filter_width = 1.5
            scene.render.image_settings.file_format = "OPEN_EXR"
            scene.render.image_settings.color_depth = "32"
            scene.render.image_settings.color_mode = "RGB"
            scene.render.filepath = os.path.join(out_dir, f"final_{i:04d}.exr")
            bpy.ops.render.render(write_still=True)
        print(f"[info] frame {i} done", flush=True)

    if stop < len(w2c_list):
        print(f"[info] chunk {args.start}..{stop} done, no meta.json")
        return
    meta = dict(poses)
    meta["w2c"] = w2c_list
    meta.update(
        {
            "gltf": os.path.abspath(args.gltf),
            "material_fixup": args.material_fixup,
            "blender_version": bpy.app.version_string,
            "gltf_to_blender": [list(r) for r in GLTF_TO_BLENDER],
            "bounds_gltf": {"min": lo, "max": hi},
            "final_samples": args.final_samples,
            "sun_strength": args.sun_strength,
            "world_strength": args.world_strength,
            "note": "position/normal EXRs are in the Blender frame (Z up); depth is the Cycles Z pass.",
        }
    )
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("[info] wrote meta.json")


if __name__ == "__main__":
    main()

"""Closeout step 2b: render per-frame diffuse irradiance (light only, albedo not included) of a Bistro trajectory, Cycles CPU.

  blender --background --python scripts/blender_irradiance.py -- --gltf <fbx> --material-fixup bistro --poses <poses.json> \
          --out <dir> [--spp 32] [--start 0] [--stop N] [--device CPU]

Same scene, fixups, lighting, camera and poses as scripts/blender_export_gbuffer.py (imported, not copied). Output per frame:
irradiance_NNNN.exr = Diffuse Direct + Diffuse Indirect light passes (everything the diffuse colour is multiplied by), denoised with the
compositor Denoise node, 32 bit linear EXR, RGB. RGB<->X's own loader (`load_exr_image(..., tonemapping=True, clamp=True)`) is applied to
these files later, so the exposure convention of its code is used unchanged. (--device is accepted and ignored: CPU only.)
"""
import os
import sys

import bpy
from mathutils import Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_export_gbuffer as G  # noqa: E402


def main():
    spp = 32
    if "--spp" in sys.argv:  # not known to blender_export_gbuffer.parse_args
        k = sys.argv.index("--spp")
        spp = int(sys.argv[k + 1])
        del sys.argv[k:k + 2]
    args = G.parse_args()
    G.reset_scene()
    G.import_scene(args.gltf)
    if args.material_fixup == "bistro":
        G.fixup_bistro_materials()
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    import json
    poses = json.load(open(args.poses))
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.resolution_x, scene.render.resolution_y = poses["width"], poses["height"]
    scene.render.resolution_percentage = 100
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.samples = spp
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = "Standard"
    vl = scene.view_layers[0]
    vl.use_pass_diffuse_direct = True
    vl.use_pass_diffuse_indirect = True
    G.add_lighting(scene, args.sun_strength, args.world_strength)
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle_y = poses["fov_y_deg"] * 3.141592653589793 / 180.0
    cam_data.clip_start, cam_data.clip_end = 0.05, 1000.0
    cam_ob = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_ob)
    scene.camera = cam_ob
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    add = nt.nodes.new("CompositorNodeMixRGB")
    add.blend_type = "ADD"
    den = nt.nodes.new("CompositorNodeDenoise")
    fo = nt.nodes.new("CompositorNodeOutputFile")
    fo.base_path = out_dir
    fo.format.file_format = "OPEN_EXR"
    fo.format.color_depth = "32"
    fo.format.color_mode = "RGB"
    fo.format.exr_codec = "ZIP"
    fo.file_slots.clear()
    fo.file_slots.new("irradiance_")
    nt.links.new(rl.outputs["DiffDir"], add.inputs[1])
    nt.links.new(rl.outputs["DiffInd"], add.inputs[2])
    nt.links.new(add.outputs["Image"], den.inputs["Image"])
    nt.links.new(den.outputs["Image"], fo.inputs["irradiance_"])

    w2c_list = poses["w2c"]
    stop = args.stop if args.stop is not None else len(w2c_list)
    for i, w2c in enumerate(w2c_list):
        if i < args.start or i >= stop:
            continue
        cam_ob.matrix_world = G.GLTF_TO_BLENDER @ Matrix(w2c).inverted()
        scene.frame_set(i)
        scene.render.filepath = os.path.join(out_dir, "_unused_")
        bpy.ops.render.render(write_still=False)
        print(f"[info] frame {i} done", flush=True)


main()

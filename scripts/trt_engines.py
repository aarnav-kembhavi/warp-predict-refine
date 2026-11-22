"""TensorRT fp16 engines for the UNet and the ControlNet (static shapes, merged LoRA), local RTX 3070 only.

  build:   python scripts/trt_engines.py build [--workspace-gb 3]      -> ~/wpr_models/trt/{unet,controlnet}_fp16.plan
  use:     from trt_engines import install; install(fd)                 (fd.unet.forward / fd.controlnet.forward replaced)

Engines are GPU specific. The UNet wrapper takes (sample, t, ehs, extra, mid, down0..11); the ControlNet wrapper takes
(sample, t, ehs, cond) and returns (down0..11, mid). Both are exported with torch.onnx (legacy exporter, opset 17) after
`fuse_lora()`, built with a limited workspace, and plugged into FrameDiffuser.denoise_from through the forward call signatures it uses.
"""
import os, sys, time
from pathlib import Path

import torch

PLAN_DIR = Path(os.path.expanduser("~/wpr_models/trt"))
UNET_PLAN, CN_PLAN = PLAN_DIR / "unet_fp16.plan", PLAN_DIR / "controlnet_fp16.plan"


class CNWrap(torch.nn.Module):
    def __init__(self, cn):
        super().__init__()
        self.cn = cn

    def forward(self, sample, t, ehs, cond):
        down, mid = self.cn(sample, t, encoder_hidden_states=ehs, controlnet_cond=cond, conditioning_scale=1.0, return_dict=False)
        return (*down, mid)


def build_engine(onnx_path, plan_path, workspace_gb):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(logger)
    net = b.create_network(0)
    parser = trt.OnnxParser(net, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("onnx parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = b.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * 2**30))
    blob = b.build_serialized_network(net, cfg)
    if blob is None:
        raise RuntimeError("engine build returned None")
    Path(plan_path).write_bytes(bytes(blob))


class Engine:
    """Named-tensor TensorRT engine over torch tensors; outputs are preallocated once (static shapes)."""

    def __init__(self, plan):
        import tensorrt as trt
        self.trt = trt
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(Path(plan).read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.out_names = [n for n in self.names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.outs = None

    def __call__(self, **feeds):
        if self.outs is None:
            self.outs = {n: torch.empty(tuple(self.engine.get_tensor_shape(n)), dtype=torch.float16, device="cuda") for n in self.out_names}
        keep = []
        for n, x in feeds.items():
            x = x.contiguous()
            keep.append(x)
            self.ctx.set_tensor_address(n, x.data_ptr())
        for n, o in self.outs.items():
            self.ctx.set_tensor_address(n, o.data_ptr())
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return self.outs


def build_all(fd, inputs, workspace_gb=3.0, log=print):
    """inputs: dict from unet_accel.capture_unet_inputs (+ 'cn' = (sample, t, ehs, cond)). Merges the LoRA first."""
    from trt_unet import export_onnx, flat_inputs  # noqa: F401
    PLAN_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if not UNET_PLAN.exists():
        export_onnx(fd, inputs["unet"], PLAN_DIR / "unet.onnx")
        torch.cuda.empty_cache()
        build_engine(PLAN_DIR / "unet.onnx", UNET_PLAN, workspace_gb)
        log("unet engine built", time.time() - t0)
    if not CN_PLAN.exists():
        w = CNWrap(fd.controlnet).eval()
        args = inputs["cn"]
        names = ["sample", "t", "ehs", "cond"]
        outs = [f"down{i}" for i in range(12)] + ["mid"]
        with torch.no_grad():
            torch.onnx.export(w, args, str(PLAN_DIR / "controlnet.onnx"), opset_version=17, input_names=names, output_names=outs,
                              do_constant_folding=True, dynamo=False)
        torch.cuda.empty_cache()
        build_engine(PLAN_DIR / "controlnet.onnx", CN_PLAN, workspace_gb)
        log("controlnet engine built", time.time() - t0)


def install(fd, use_controlnet=True):
    """Replace fd.unet.forward (and fd.controlnet.forward) by the engines. The LoRA must already be merged."""
    ue = Engine(UNET_PLAN)

    def unet_fwd(sample, timestep, encoder_hidden_states, extra_conditions=None, controlnet_down_block_res_samples=None,
                 controlnet_mid_block_res_sample=None, return_dict=False, **kw):
        feeds = {"sample": sample, "t": timestep.reshape(1).float(), "ehs": encoder_hidden_states, "extra": extra_conditions[0],
                 "mid": controlnet_mid_block_res_sample}
        for i, d in enumerate(controlnet_down_block_res_samples):
            feeds[f"down{i}"] = d
        return (ue(**feeds)["eps"],)

    fd.unet.forward = unet_fwd
    if use_controlnet:
        ce = Engine(CN_PLAN)

        def cn_fwd(sample, timestep, encoder_hidden_states, controlnet_cond, conditioning_scale=1.0, return_dict=False, **kw):
            o = ce(sample=sample, t=timestep.reshape(1).float(), ehs=encoder_hidden_states, cond=controlnet_cond)
            return [o[f"down{i}"] for i in range(12)], o["mid"]

        fd.controlnet.forward = cn_fwd
    # free the PyTorch copies: with both engines resident the 8 GB card oversubscribes and slows everything down
    fd.unet.to("cpu")
    if use_controlnet:
        fd.controlnet.to("cpu")
    torch.cuda.empty_cache()
    print("free/total MB after install", [x // 2**20 for x in torch.cuda.mem_get_info()], flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    from wpr import config as C
    from wpr.diffusion.methods import frame0
    from wpr.diffusion.sequence import frame_seed, quantize8
    from wpr.eval import references as ref
    from wpr.raster import gbuffer_io as gio
    from wpr.seqio import load_pack, to_raw_frame
    from unet_accel import capture_unet_inputs
    from trt_unet import flat_inputs  # noqa: F401
    cfg = C.load_config("configs/m2_speed.yaml")
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    seq = load_pack(C.REPO / cfg["pack"] / "fast_turn", n_frames=3)
    dev = fd.device
    with torch.inference_mode():
        img0, _ = frame0(fd, seq, conv, 0)
        prev = quantize8(img0)
        base0 = gio.to_fd_channels(to_raw_frame(seq.gb[0].to(dev), seq.poses[0]), conv)["basecolor"]
        gbuf, _ = ref.gbuffer_for(seq.gb[1].to(dev), seq.poses[1], conv, prev, base0)
        ng, vg = fd.generators(frame_seed(0, 1))
        cond = fd.encode_image(prev, generator=vg)
        noise = fd.initial_noise(ng, 512, 512)
        fd.pipe.fuse_lora()
        u = capture_unet_inputs(fd, gbuf, cond, noise)
        sched = fd.scheduler
        t = sched.timesteps[0]
        cn_args = (u["sample"], t.reshape(1).float(), u["encoder_hidden_states"], gbuf.to(fd.controlnet.dtype))
        build_all(fd, {"unet": u, "cn": cn_args}, workspace_gb=float(sys.argv[2]) if len(sys.argv) > 2 else 3.0)

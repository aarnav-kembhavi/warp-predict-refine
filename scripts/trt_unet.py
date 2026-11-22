"""G-M2 approach 2: UNet (LoRA merged) -> ONNX -> TensorRT fp16 engine, on the LOCAL RTX 3070.

  python scripts/trt_unet.py configs/m2_speed.yaml [--workspace-gb 3] [--skip-build]

Steps: merge the ControlLoRA into the UNet (fuse_lora), export a wrapper whose inputs are
(sample, timestep, encoder_hidden_states, extra latent, 12 ControlNet down residuals, 1 mid residual), build an fp16
engine with a limited workspace, then time the engine against the fp16 eager UNet (UNet stage only, CUDA events, 200 calls)
and compare the 3 step image (full VAE decode) with the fp16 eager image of the same seed/inputs: LPIPS.
Everything is written to runs/<date>_trt_unet/summary.json; failures are logged with a traceback tail.
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import torch

from wpr import config as C
from wpr import runlog
from wpr.diffusion.methods import frame0
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.eval import metrics
from wpr.eval import references as ref
from wpr.raster import gbuffer_io as gio
from wpr.seqio import load_pack, to_raw_frame

sys.path.insert(0, str(C.REPO / "scripts"))
from unet_accel import capture_unet_inputs, pct, time_unet  # noqa: E402

PLAN_DIR = Path(os.path.expanduser("~/wpr_models/trt"))


class Wrap(torch.nn.Module):
    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, sample, t, ehs, extra, mid, *down):
        return self.unet(sample, t, ehs, extra_conditions=[extra], controlnet_down_block_res_samples=list(down),
                         controlnet_mid_block_res_sample=mid, return_dict=False)[0]


def flat_inputs(inp):
    return (inp["sample"], inp["timestep"].reshape(1).float(), inp["encoder_hidden_states"], inp["extra_conditions"][0],
            inp["controlnet_mid_block_res_sample"], *inp["controlnet_down_block_res_samples"])


def export_onnx(fd, inp, path):
    w = Wrap(fd.unet).eval()
    args = flat_inputs(inp)
    names = ["sample", "t", "ehs", "extra", "mid"] + [f"down{i}" for i in range(len(args) - 5)]
    with torch.no_grad():
        torch.onnx.export(w, args, str(path), opset_version=17, input_names=names, output_names=["eps"],
                          do_constant_folding=True, dynamo=False)
    return names


def build_engine(onnx_path, plan_path, workspace_gb):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(logger)
    net = b.create_network(0)
    parser = trt.OnnxParser(net, logger)
    ok = parser.parse_from_file(str(onnx_path))
    if not ok:
        raise RuntimeError("onnx parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = b.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * 2**30))
    blob = b.build_serialized_network(net, cfg)
    if blob is None:
        raise RuntimeError("engine build returned None")
    Path(plan_path).write_bytes(bytes(blob))


class TRTUnet:
    def __init__(self, plan_path, device="cuda"):
        import tensorrt as trt
        self.trt = trt
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = rt.deserialize_cuda_engine(Path(plan_path).read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.out = None

    def __call__(self, sample, t, ehs, extra, mid, *down):
        feeds = dict(zip(["sample", "t", "ehs", "extra", "mid"] + [f"down{i}" for i in range(len(down))],
                         [sample, t.reshape(1).float(), ehs, extra, mid, *down]))
        if self.out is None:
            self.out = torch.empty_like(sample)
        for n, x in feeds.items():
            self.ctx.set_tensor_address(n, x.contiguous().data_ptr())
        self.ctx.set_tensor_address("eps", self.out.data_ptr())
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return self.out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--workspace-gb", type=float, default=3.0)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--frames", type=int, default=8)
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    assert "3070" in torch.cuda.get_device_name(0)
    run_dir = runlog.new_run("trt_unet", dict(cfg, workspace_gb=args.workspace_gb), args.config)
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    seq = load_pack(C.REPO / cfg["pack"] / "fast_turn", n_frames=args.frames + 1)
    dev, seed = fd.device, cfg["seed"]
    img0, _ = frame0(fd, seq, conv, seed)
    prev = quantize8(img0)
    base0 = gio.to_fd_channels(to_raw_frame(seq.gb[0].to(dev), seq.poses[0]), conv)["basecolor"]
    cases = []
    for t in range(1, args.frames + 1):
        gbuf, _ = ref.gbuffer_for(seq.gb[t].to(dev), seq.poses[t], conv, prev, base0)
        ng, vg = fd.generators(frame_seed(seed, t))
        cases.append((gbuf, fd.encode_image(prev, generator=vg), fd.initial_noise(ng, *gbuf.shape[-2:])))

    def render(cases_):
        return [fd.decode_latent(fd.denoise(g, c, 3, n.clone())) for g, c, n in cases_]

    inp0 = capture_unet_inputs(fd, *cases[0])
    eager = render(cases)
    res["eager"] = time_unet(fd, inp0)  # LoRA still unmerged = the preregistered fp16 eager reference
    print("eager", res["eager"], flush=True)
    try:
        fd.pipe.fuse_lora()  # merged weights for export
        PLAN_DIR.mkdir(parents=True, exist_ok=True)
        onnx_path, plan = PLAN_DIR / "unet.onnx", PLAN_DIR / "unet_fp16.plan"
        if not args.skip_build:
            t0 = time.time()
            export_onnx(fd, inp0, onnx_path)
            res["onnx_export_s"] = time.time() - t0
            res["onnx_mb"] = onnx_path.stat().st_size / 2**20
            print("onnx ok", res["onnx_mb"], flush=True)
            t0 = time.time()
            torch.cuda.empty_cache()
            build_engine(onnx_path, plan, args.workspace_gb)
            res["engine_build_s"] = time.time() - t0
            print("engine ok", flush=True)
        trt_unet = TRTUnet(plan)
        orig = fd.unet.forward

        def fwd(sample, timestep, encoder_hidden_states, extra_conditions=None, controlnet_down_block_res_samples=None,
                controlnet_mid_block_res_sample=None, return_dict=False, **kw):
            return (trt_unet(sample, timestep, encoder_hidden_states, extra_conditions[0], controlnet_mid_block_res_sample,
                             *controlnet_down_block_res_samples),)

        fd.unet.forward = fwd
        outs = render(cases)  # warm-up + quality
        res["trt_unet_stage"] = time_unet(fd, inp0)
        res["speedup_p50"] = res["eager"]["p50_ms"] / res["trt_unet_stage"]["p50_ms"]
        lp = [metrics.lpips_distance(a, b) for a, b in zip(outs, eager)]
        res["lpips_vs_eager_per_frame"] = lp
        res["lpips_vs_eager_mean"], res["lpips_vs_eager_max"] = float(np.mean(lp)), float(np.max(lp))
        res["vram_peak_mb"] = torch.cuda.max_memory_reserved() / 2**20
        res["status"] = "ok"
        fd.unet.forward = orig
    except Exception as e:
        res["status"] = "failed"; res["error"] = repr(e)[:600]; res["traceback_tail"] = traceback.format_exc()[-2000:]
    (run_dir / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "lpips_vs_eager_per_frame"}, indent=1))
    print("run dir:", run_dir)


if __name__ == "__main__":
    with torch.inference_mode():
        main()

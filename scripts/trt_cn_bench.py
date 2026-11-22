import sys, time, torch, numpy as np
sys.path.insert(0, "scripts")
import trt_engines as T
e = T.Engine(T.CN_PLAN)
print([(n, tuple(e.engine.get_tensor_shape(n)), e.engine.get_tensor_dtype(n)) for n in e.names][:6])
sample = torch.randn(1, 4, 64, 64, dtype=torch.float16, device="cuda"); t = torch.tensor([500.0], device="cuda")
ehs = torch.randn(1, 77, 768, dtype=torch.float16, device="cuda"); cond = torch.randn(1, 10, 512, 512, dtype=torch.float16, device="cuda")
for _ in range(5): e(sample=sample, t=t, ehs=ehs, cond=cond)
torch.cuda.synchronize(); ts = []
for _ in range(50):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); e(sample=sample, t=t, ehs=ehs, cond=cond); b.record(); b.synchronize(); ts.append(a.elapsed_time(b))
print("controlnet engine ms p50", np.median(ts))
e2 = T.Engine(T.UNET_PLAN)
print([(n, e2.engine.get_tensor_dtype(n)) for n in e2.names][:5])

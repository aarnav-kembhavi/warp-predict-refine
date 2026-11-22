import torch, json, numpy as np
from wpr import runlog
x = torch.empty(256 * 2**20 // 4, device="cuda"); y = torch.empty_like(x); x.normal_()
for _ in range(5): y.copy_(x)
ts = []
for _ in range(30):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); y.copy_(x); b.record(); b.synchronize(); ts.append(a.elapsed_time(b))
gbps = 2 * x.numel() * 4 / (np.median(ts) * 1e-3) / 1e9
rd = runlog.new_run("mem_peak_copy", {"bytes_each_way": x.numel() * 4})
(rd / "summary.json").write_text(json.dumps({"copy_GBps_read_plus_write": gbps, "gpu": torch.cuda.get_device_name(0), "ms_p50": float(np.median(ts))}, indent=1))
print(gbps, rd)

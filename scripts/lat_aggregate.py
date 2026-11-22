"""Aggregate the repeated latency runs of scripts/lat_repeats.sh: median and bootstrap 95% CI (2000 resamples of the repeats)."""
import glob, json, re, sys
import numpy as np

def load():
    reps = {}
    for f in sorted(glob.glob("runs/*_move1_latency_rep*/latency.json")):
        m = re.search(r"_rep(\d+)([ABC])/", f.replace("\\", "/"))
        r, g = int(m.group(1)), m.group(2)
        d = json.load(open(f))
        reps.setdefault(r, {}).update(d["variants"])
        reps[r].setdefault("_validity", {}).update(d.get("validity_lpips_vs_eager", {}))
        reps[r].setdefault("_files", []).append(f.split("runs/")[-1].split("/")[0])
    return reps

def ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = [np.median(rng.choice(x, len(x))) for _ in range(n)]
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

reps = load()
full = {r: v for r, v in reps.items() if all(k in v for k in ("B0", "k3_ft", "full_stack", "full_stack_trt"))}
print("complete repeats:", sorted(full))
get = lambda k, f: [f(v[k]) for v in full.values()]  # noqa: E731
p50 = lambda s: s["ms_p50"]  # noqa: E731
unet = lambda s: s["stage_ms_median_instrumented"]["unet"]  # noqa: E731
out = {"repeats": sorted(full), "run_dirs": {r: v["_files"] for r, v in full.items()}}
for name in ("B0", "k3_ft", "full_stack", "full_stack_trt"):
    out[f"{name}_p50_ms"] = ci(get(name, p50))
for name in ("k3_ft", "full_stack", "full_stack_trt"):
    out[f"{name}_unet_stage_ms"] = ci(get(name, unet))
b0 = np.array(get("B0", p50))
out["speedup_vs_B0_full_stack_compile"] = ci(b0 / np.array(get("full_stack", p50)))
out["speedup_vs_B0_full_stack_trt"] = ci(b0 / np.array(get("full_stack_trt", p50)))
out["speedup_vs_B0_k3_ft"] = ci(b0 / np.array(get("k3_ft", p50)))
eu = np.array(get("k3_ft", unet))
out["G-M2_unet_stage_speedup_compile_stack"] = ci(eu / np.array(get("full_stack", unet)))
out["unet_stage_speedup_trt_stack_(stage timer)"] = ci(eu / np.array(get("full_stack_trt", unet)))
out["validity_lpips_max"] = {n: max(v["_validity"][n]["max"] for v in full.values() if n in v["_validity"]) for n in ("full_stack", "full_stack_trt")}
json.dump(out, open("docs/m2/../lat_repeats_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))

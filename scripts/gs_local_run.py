"""Local (WSL, 3070) counterpart of the Kaggle 3DGS kernel (scripts/kaggle_3dgs.py): same trainer, same arguments, one run at a time.
Memory guard: a run is not started, and a running one is killed, when Windows free memory < 4 GB (read from /proc/meminfo of the
WSL VM is not the same thing, so the guard reads the Windows value through powershell.exe).

  python scripts/gs_local_run.py <jobs.json> <out_dir> [compare_a,compare_b]

jobs.json: list of {name, scene, seed, steps}. Output: <out_dir>/results.json (+ compare.json).
Env expected: conda env `gs` (torch 2.4.1+cu121, gsplat 1.5.3 prebuilt wheel), gsplat tag v1.5.3 cloned at ~/gsplat153.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

HOME = Path.home()
GS = HOME / "gsplat153"
DATA = HOME / "gsdata"
URL = "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
TAG = "v1.5.3"
COMMIT = "937e29912570c372bed6747a5c9bf85fed877bae"


def win_free_gb():
    try:
        r = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB"],
                           capture_output=True, text=True, timeout=30)
        return float(r.stdout.strip().replace(",", "."))
    except Exception:
        return 99.0


def patch_seed():
    t = GS / "examples" / "simple_trainer.py"
    s = t.read_text()
    if "seed: int" not in s:
        assert "set_random_seed(42 + local_rank)" in s
        s = s.replace("    disable_viewer: bool = False", "    disable_viewer: bool = False\n    seed: int = 42", 1)
        s = s.replace("set_random_seed(42 + local_rank)", "set_random_seed(cfg.seed + local_rank)")
        t.write_text(s)


def fetch(scene):
    d = DATA / scene
    if (d / "sparse").is_dir():
        return d
    from remotezip import RemoteZip
    with RemoteZip(URL) as z:
        names = [n for n in z.namelist() if n.startswith(f"{scene}/images/") or n.startswith(f"{scene}/images_2/") or n.startswith(f"{scene}/sparse/")]
        print("fetching", scene, len(names), "files", flush=True)
        for n in names:
            if not n.endswith("/"):
                z.extract(n, str(DATA))
    return d


def tensors(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return {k: v.detach().cpu() for k, v in ck["splats"].items()}


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    compare = sys.argv[3].split(",") if len(sys.argv) > 3 else []
    patch_seed()
    drv = subprocess.run("nvidia-smi --query-gpu=driver_version --format=csv,noheader", shell=True,
                         capture_output=True, text=True).stdout.split()[0]
    env = {"gpu": torch.cuda.get_device_name(0), "env_driver": drv, "env_torch": torch.__version__,
           "env_cuda": torch.version.cuda, "env_gsplat_tag": TAG, "env_gsplat_commit": COMMIT}
    res_p = out / "results.json"
    res = json.loads(res_p.read_text()) if res_p.exists() else []
    done = {r["name"] for r in res if not r.get("error") and r.get("rc") == 0}
    kept = {}
    for j in jobs:
        if j["name"] in done:
            continue
        if win_free_gb() < 4.0:
            print("MEMORY GUARD: Windows free < 4 GB, stopping before", j["name"], flush=True)
            break
        d = fetch(j["scene"])
        rd = out / "runs" / j["name"]
        rd.mkdir(parents=True, exist_ok=True)
        steps = int(j["steps"])
        cmd = (f"cd {GS}/examples && python simple_trainer.py default --data-dir {d} --data-factor 2 --test-every 8 "
               f"--result-dir {rd} --max-steps {steps} --eval-steps {steps} --save-steps {steps} --disable-viewer "
               f"--lpips-net vgg --seed {int(j['seed'])}")
        t0 = time.time()
        p = subprocess.Popen(cmd, shell=True, stdout=open(rd / "train.log", "w"), stderr=subprocess.STDOUT)
        guard = False
        while p.poll() is None:
            time.sleep(10)
            if win_free_gb() < 4.0:
                p.kill()
                subprocess.run("pkill -f simple_trainer.py", shell=True)
                guard = True
                break
        rec = {"name": j["name"], "scene": j["scene"], "seed": j["seed"], "steps": steps, "rc": -9 if guard else p.returncode,
               "seconds": round(time.time() - t0, 1), **env}
        if guard:
            rec["error"] = "memory guard"
            print("MEMORY GUARD: killed", j["name"], flush=True)
        else:
            try:
                st = json.loads((rd / "stats" / f"val_step{steps - 1:04d}.json").read_text())
                rec.update(st)
                ckp = rd / "ckpts" / f"ckpt_{steps - 1}_rank0.pt"
                tn = tensors(ckp)
                h = hashlib.sha256()
                for k in sorted(tn):
                    h.update(tn[k].contiguous().numpy().tobytes())
                rec["param_sha256"] = h.hexdigest()
                rec["n_gaussians"] = int(tn["means"].shape[0])
                if j["name"] in compare:
                    kept[j["name"]] = tn
                else:
                    ckp.unlink()
            except Exception as e:
                rec["error"] = repr(e)
        res = [r for r in res if r["name"] != j["name"]] + [rec]
        res_p.write_text(json.dumps(res, indent=1))
        print("job done", json.dumps(rec), flush=True)
        if guard:
            break
    if len(kept) == 2:
        a, b = [kept[n] for n in compare]
        cmp = {"jobs": ",".join(compare), "bitwise_identical_all": True, "tensors": {}}
        for k in a:
            eq = a[k].shape == b[k].shape and bool(torch.equal(a[k], b[k]))
            e = {"shape": list(a[k].shape), "identical": eq}
            if not eq and a[k].shape == b[k].shape:
                dd = (a[k].double() - b[k].double()).abs()
                e.update({"n_diff": int((a[k] != b[k]).sum()), "numel": a[k].numel(), "max_abs_diff": float(dd.max())})
            cmp["tensors"][k] = e
            cmp["bitwise_identical_all"] &= eq
        (out / "compare.json").write_text(json.dumps(cmp, indent=1))
        print("COMPARE", json.dumps(cmp), flush=True)


if __name__ == "__main__":
    main()

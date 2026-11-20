"""Push a Kaggle GPU kernel that trains gsplat (reference trainer examples/simple_trainer.py) on Mip-NeRF 360 scenes.
Preregistered in docs/SESSION_LOG.md (Gate 1, 3DGS noise floor). Credentials come from .env via kaggle_launch (never printed).

  python scripts/kaggle_3dgs.py push --account 1 --name g1-day0 --jobs '[{"name":"a","scene":"bonsai","seed":0,"steps":7000}, ...]' [--compare a,b]

Each job: gsplat trainer with data_factor 2, test_every 8, lpips vgg, default strategy, the seed given (the trainer hard codes
seed 42; the only code change is a `seed` config field, applied by sed in the kernel). Only the scene's images_2 and sparse
files are fetched from the public 360_v2.zip by HTTP range requests. Per job the kernel writes metrics, the sha256 of the final
parameters and the training time to /kaggle/working/out/results.json; with --compare it also compares the final parameter
tensors of two jobs bitwise.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaggle_launch as KL  # noqa: E402

GSPLAT_COMMIT = "937e29912570c372bed6747a5c9bf85fed877bae"  # tag v1.5.3

KERNEL = r'''
import hashlib, json, os, subprocess, sys, time
W = "/kaggle/working"; TMP = "/kaggle/temp"; os.makedirs(TMP, exist_ok=True); OUT = W + "/out"; os.makedirs(OUT, exist_ok=True)
JOBS = json.loads(r"""__JOBS__""")
COMPARE = "__COMPARE__"
COMMIT = "__COMMIT__"
URL = "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
LOG = open(OUT + "/kernel.log", "a")

def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

def sh(c, check=True, env=None):
    say("+", c)
    r = subprocess.run(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    say(r.stdout[-3500:])
    if check and r.returncode:
        raise SystemExit(f"failed: {c} rc={r.returncode}")
    return r

say("start", time.strftime("%H:%M:%S"))
sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; python -c 'import torch;print(torch.__version__, torch.version.cuda)'; df -h /kaggle/working | tail -1; nvcc --version | tail -2")
sh("pip uninstall -y -q datasets", check=False)
sh("pip install -q remotezip tyro viser 'imageio[ffmpeg]' scikit-learn tensorly piexif 'torchmetrics[image]' lpips opencv-python-headless tensorboard pyyaml matplotlib ninja scipy splines")
sh("pip install -q --no-build-isolation git+https://github.com/rmbrualla/pycolmap@cc7ea4b7301720ac29287dbe450952511b32125e git+https://github.com/nerfstudio-project/nerfview@4538024fe0d15fd1a0e4d760f3695fc44ca72787", check=False)
sh("sed -i 's/np.uint64(-1)/np.uint64(2**64-1)/g' $(pip show pycolmap | sed -n 's/^Location: //p')/pycolmap/*.py", check=False)   # the pycolmap fork breaks under numpy 2
os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"
os.environ["MAX_JOBS"] = "4"
sh("pip install -q --no-build-isolation git+https://github.com/rahul-goel/fused-ssim@328dc9836f513d00c4b5bc38fe30478b4435cbb5 git+https://github.com/harry7557558/fused-bilagrid@90f9788e57d3545e3a033c1038bb9986549632fe", check=False)
if not os.path.isdir(TMP + "/gsplat"):
    sh(f"cd {TMP} && git clone -q https://github.com/nerfstudio-project/gsplat.git && cd gsplat && git checkout -q {COMMIT}")
sh(f"cd {TMP}/gsplat && git submodule update --init --recursive && git log -1 --format=%H && BUILD_NO_CUDA=1 pip install -q --no-build-isolation -e .")
T = TMP + "/gsplat/examples/simple_trainer.py"
src = open(T).read()
if "seed: int" not in src:   # the only code change: a seed field (the trainer hard codes 42)
    src = src.replace("    disable_viewer: bool = False", "    disable_viewer: bool = False\n    seed: int = 42", 1)
    assert "set_random_seed(42 + local_rank)" in src
    src = src.replace("set_random_seed(42 + local_rank)", "set_random_seed(cfg.seed + local_rank)")
    open(T, "w").write(src)
def fetch(scene):
    d = f"{TMP}/data/{scene}"
    if os.path.isdir(d + "/sparse"):
        return d
    from remotezip import RemoteZip
    with RemoteZip(URL) as z:
        names = [n for n in z.namelist() if n.startswith(f"{scene}/images/") or n.startswith(f"{scene}/images_2/") or n.startswith(f"{scene}/sparse/")]
        say("fetching", scene, len(names), "files")
        for n in names:
            if not n.endswith("/"):
                z.extract(n, TMP + "/data")
    return d

def tensors(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sp = ck["splats"]
    return {k: v.detach().cpu() for k, v in sp.items()}

sh("cd /kaggle/temp && TORCH_CUDA_ARCH_LIST=7.5 python -c 'from gsplat.cuda._backend import _C; print(chr(106)+chr(105)+chr(116)+\" ok\")'", check=False)
import concurrent.futures as cf, queue, threading
import torch
NGPU = max(1, torch.cuda.device_count())
ENV = {"gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "torch": torch.__version__,
       "cuda": torch.version.cuda, "gsplat_commit": COMMIT, "gsplat_tag": "v1.5.3",
       "driver": subprocess.run("nvidia-smi --query-gpu=driver_version --format=csv,noheader", shell=True, stdout=subprocess.PIPE, text=True).stdout.split()[0:1]}
say("ENV", json.dumps(ENV))
res, ck_of, lock = [], {}, threading.Lock()
gpuq = queue.Queue()
for i in range(NGPU):
    gpuq.put(i)
fetched = set()
for j in JOBS:
    if j["scene"] not in fetched:
        fetch(j["scene"]); fetched.add(j["scene"])

def run_job(j):
    g = gpuq.get()
    try:
        t0 = time.time()
        d = f"{TMP}/data/{j['scene']}"
        rd = f"{TMP}/runs/{j['name']}"
        os.makedirs(rd, exist_ok=True)
        steps = int(j["steps"])
        cmd = (f"cd {TMP}/gsplat/examples && CUDA_VISIBLE_DEVICES={g} python simple_trainer.py default --data-dir {d} --data-factor 2 "
               f"--test-every 8 --result-dir {rd} --max-steps {steps} --eval-steps {steps} --save-steps {steps} --disable-viewer "
               f"--lpips-net vgg --seed {int(j['seed'])}")
        r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        with lock:
            say("job", j["name"], "gpu", g, "rc", r.returncode, r.stdout[-1500:])
        rec = {"name": j["name"], "scene": j["scene"], "seed": j["seed"], "steps": steps, "rc": r.returncode, "gpu_index": g,
               "gpu": ENV["gpus"][g], "seconds": round(time.time() - t0, 1), **{"env_" + k: v for k, v in ENV.items() if k != "gpus"}}
        try:
            st = json.load(open(f"{rd}/stats/val_step{steps - 1:04d}.json"))
            rec.update(st)
            ckp = f"{rd}/ckpts/ckpt_{steps - 1}_rank0.pt"
            tn = tensors(ckp)
            h = hashlib.sha256()
            for k in sorted(tn):
                h.update(tn[k].contiguous().numpy().tobytes())
            rec["param_sha256"] = h.hexdigest()
            rec["n_gaussians"] = int(tn["means"].shape[0])
            if COMPARE and j["name"] in COMPARE.replace(";", ",").split(","):
                ck_of[j["name"]] = tn
            else:
                os.remove(ckp)
        except Exception as e:
            rec["error"] = repr(e)
        with lock:
            res.append(rec)
            json.dump(res, open(OUT + "/results.json", "w"), indent=1)
            say("job done", json.dumps(rec))
    finally:
        gpuq.put(g)

with cf.ThreadPoolExecutor(max_workers=NGPU) as ex:
    list(ex.map(run_job, JOBS))
if COMPARE:
    allc = {}
    for pair in COMPARE.split(";"):
        n1, n2 = pair.split(",")
        if n1 not in ck_of or n2 not in ck_of:
            continue
        a, b = ck_of[n1], ck_of[n2]
        cmp = {"jobs": pair, "bitwise_identical_all": True, "tensors": {}}
        for k in a:
            eq = a[k].shape == b[k].shape and bool(torch.equal(a[k], b[k]))
            e = {"shape": list(a[k].shape), "identical": eq}
            if not eq and a[k].shape == b[k].shape:
                d = (a[k].double() - b[k].double()).abs()
                e.update({"n_diff": int((a[k] != b[k]).sum()), "numel": a[k].numel(), "max_abs_diff": float(d.max())})
            cmp["tensors"][k] = e
            cmp["bitwise_identical_all"] &= eq
        allc[pair] = cmp
    json.dump(allc, open(OUT + "/compare.json", "w"), indent=1)
    say("COMPARE", json.dumps(allc))
say("end", time.strftime("%H:%M:%S"))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push"])
    ap.add_argument("--account", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--jobs", required=True, help="JSON list of {name, scene, seed, steps}")
    ap.add_argument("--compare", default="", help="two job names whose final parameters are compared bitwise")
    ap.add_argument("--no-gpu", action="store_true")
    a = ap.parse_args()
    jobs = json.loads(a.jobs)
    user, _ = KL.creds(a.account)
    slug = f"wpr-{a.name}".replace("_", "-").lower()
    d = KL.REPO / "data" / "kaggle" / "kernels" / f"{a.account}_{slug}"
    d.mkdir(parents=True, exist_ok=True)
    script = (KERNEL.replace("__JOBS__", json.dumps(jobs)).replace("__COMPARE__", a.compare)
              .replace("__COMMIT__", GSPLAT_COMMIT))
    compile(script, "run.py", "exec")   # syntax check of the generated kernel
    (d / "run.py").write_text(script, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": not a.no_gpu, "enable_internet": True,
        **({} if a.no_gpu else {"machine_shape": "NvidiaTeslaT4"}),
        "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, indent=1))
    r = KL.kaggle(a.account, "kernels", "push", "-p", str(d))
    print((r.stdout + r.stderr).strip()[-1500:])
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()

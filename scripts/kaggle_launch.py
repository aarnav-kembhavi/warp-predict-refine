"""Run repo experiments on Kaggle GPUs. Run from Windows (or anywhere with `pip install kaggle`).

  python scripts/kaggle_launch.py push  --account 2 --name fc-sweep --cmd "python scripts/foo.py configs/x.yaml"
  python scripts/kaggle_launch.py status --account 2 --name fc-sweep
  python scripts/kaggle_launch.py fetch --account 2 --name fc-sweep      # -> runs/kaggle/<name>/

Accounts come from .env (never committed): KAGGLE_USERNAME / KAGGLE_API_TOKEN, KAGGLE2_*, KAGGLE3_*.
The kernel carries the current working tree (src, scripts, configs, tests) as a base64 tarball, so no
push to GitHub is needed. It clones FrameDiffuser at the pinned commit, downloads the public weights,
and mounts the private dataset <user>/wpr-pack-v1 (60 frames per trajectory of the standard pack,
float16; made on 2026-11-16) at data/seq/bistro_interior. Everything under runs/ comes back as kernel
output (*.pt files are dropped).
"""

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FD_COMMIT = "b39f9af"

KERNEL = r'''
import base64, io, os, subprocess, sys, tarfile, glob, shutil
CODE = "__CODE__"
CMDS = __CMDS__
R = "/kaggle/working/repo"
os.makedirs(R, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:gz").extractall(R)
def sh(c, **k):
    print("$", c, flush=True); return subprocess.run(c, shell=True, **k)
sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
sh("pip uninstall -q -y torchao 2>&1 | tail -1")
sh("pip install -q diffusers==0.39.0 peft==0.21.2 lpips==0.1.4 transformers==4.57.6 2>&1 | tail -2")
sh(f"git clone -q https://github.com/ObeissWenger/FrameDiffuser {R}/third_party/FrameDiffuser || true")
if not os.path.exists(f"{R}/third_party/FrameDiffuser/.git"):
    sh(f"git clone -q __FD_URL__ {R}/third_party/FrameDiffuser")
sh(f"cd {R}/third_party/FrameDiffuser && git checkout -q __FD_COMMIT__")
M = "/tmp/wpr_models"
for env in ["Hillside", "DowntownWest"]:
    B = f"https://huggingface.co/Obeisswenger/FrameDiffuser-Models/resolve/main/{env}"
    os.makedirs(f"{M}/{env}/controlnet", exist_ok=True)
    lora = "controllora.safetensors" if env == "Hillside" else "pytorch_lora_weights.safetensors"
    for f in ["controlnet/config.json", "controlnet/diffusion_pytorch_model.safetensors", lora]:
        sh(f"curl -sfL --retry 5 -o {M}/{env}/{f} {B}/{f}")
    print(env, "weights:", sorted(os.listdir(f"{M}/{env}")), flush=True)
hits = glob.glob("/kaggle/input/**/bistro_interior", recursive=True)
print("pack:", hits, flush=True)
os.makedirs(f"{R}/data/seq", exist_ok=True)
os.symlink(hits[0], f"{R}/data/seq/bistro_interior")
for name in ["bistro_exterior", "gdec", "ckpt"]:
    more = [h for h in glob.glob(f"/kaggle/input/**/{name}", recursive=True) if os.path.isdir(h)]
    if name == "ckpt":  # the folder that actually holds the .gdec files (zip extraction may nest it)
        more = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/ckpt/**/*.gdec", recursive=True)})
    if more:
        dst = (f"{R}/data/seq/{name}" if name.startswith("bistro") else f"{R}/ckpt" if name == "ckpt"
               else f"{R}/data/{name}")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.symlink(more[0], dst)
        print("linked", more[0], "->", dst, flush=True)
env = dict(os.environ, WPR_MODELS=M, PYTHONPATH=f"{R}/src:{R}/third_party/FrameDiffuser", PYTHONUNBUFFERED="1")
for c in CMDS:
    r = sh(c, cwd=R, env=env)
    print("exit", r.returncode, flush=True)
for p in glob.glob(f"{R}/runs/**/b0_outputs.pt", recursive=True):
    os.remove(p)
if os.path.isdir(f"{R}/runs"):
    shutil.copytree(f"{R}/runs", "/kaggle/working/runs", dirs_exist_ok=True)
shutil.rmtree(R, ignore_errors=True)
'''


def load_env():
    env = {}
    for line in (REPO / ".env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def creds(account: int):
    e = load_env()
    sfx = "" if account == 1 else str(account)
    return e[f"KAGGLE{sfx}_USERNAME"], e[f"KAGGLE{sfx}_API_TOKEN"]


def kaggle(account, *args):
    user, tok = creds(account)
    env = dict(os.environ, KAGGLE_USERNAME=user, KAGGLE_API_TOKEN=tok)
    env.pop("KAGGLE_KEY", None)
    return subprocess.run([sys.executable, "-m", "kaggle.cli", *args], env=env, text=True, capture_output=True)


def tarball() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for top in ("src", "scripts", "configs", "tests"):
            for p in sorted((REPO / top).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".yaml", ".sh", ".json"):
                    tf.add(p, arcname=str(p.relative_to(REPO)).replace("\\", "/"))
    return base64.b64encode(buf.getvalue()).decode()


def fd_url() -> str:
    out = subprocess.run(["git", "-C", str(REPO), "config", "-f", ".gitmodules", "--get",
                          "submodule.third_party/FrameDiffuser.url"], capture_output=True, text=True).stdout.strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "status", "fetch"])
    ap.add_argument("--account", type=int, default=1)
    ap.add_argument("--name", required=True)
    ap.add_argument("--cmd", action="append", default=[])
    ap.add_argument("--extra-dataset", action="append", default=[], help="e.g. wpr-gdec-v1, wpr-ext-pack-v1")
    ap.add_argument("--dataset", default="wpr-pack-v1", help="wpr-pack-v1 (60 frames) or wpr-pack-v2 (150 frames)")
    args = ap.parse_args()
    user, _ = creds(args.account)
    slug = f"wpr-{args.name}".replace("_", "-").lower()
    if args.action == "push":
        d = REPO / "data" / "kaggle" / "kernels" / f"{args.account}_{slug}"
        d.mkdir(parents=True, exist_ok=True)
        script = (KERNEL.replace("__CODE__", tarball()).replace("__CMDS__", json.dumps(args.cmd))
                  .replace("__FD_URL__", fd_url()).replace("__FD_COMMIT__", FD_COMMIT))
        (d / "run.py").write_text(script, encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [f"{user}/{d}" for d in [args.dataset] + args.extra_dataset], "competition_sources": [], "kernel_sources": [],
        }, indent=1))
        r = kaggle(args.account, "kernels", "push", "-p", str(d))
    elif args.action == "status":
        r = kaggle(args.account, "kernels", "status", f"{user}/{slug}")
    else:
        out = REPO / "runs" / "kaggle" / args.name
        out.mkdir(parents=True, exist_ok=True)
        r = kaggle(args.account, "kernels", "output", f"{user}/{slug}", "-p", str(out))
    print((r.stdout + r.stderr).strip()[-3000:])
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()

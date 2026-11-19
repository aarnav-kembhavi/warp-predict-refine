"""Render G-buffer EXRs on a Kaggle GPU with the SAME Blender build as the local renders.

  python scripts/kaggle_render.py push --account 1 --name m2-render-chk --poses data/trajectories/X.json \
      --scene-out fast_turn_b --start 0 --stop 5
  python scripts/kaggle_launch.py status --account 1 --name m2-render-chk
  python scripts/kaggle_launch.py fetch  --account 1 --name m2-render-chk      # -> runs/kaggle/m2-render-chk/raw/

The kernel: installs Blender 4.2.3 LTS (official linux-x64 tarball, the version of the local renders, hash
0e22e4fcea03, built 2024-10-14), fetches the Bistro asset with scripts/fetch_assets.py, and runs
scripts/blender_export_gbuffer.py headless with the EXACT local poses file (shipped inside the kernel, so the
cameras are identical by construction) and the same arguments as scripts/render_ext_pack.sh
(--material-fixup bistro --final-samples 64 --final-first-only --device CUDA) plus --start/--stop.
Outputs land in /kaggle/working/raw/<scene-out>/ (never committed; EXRs are gitignored).
"""
import argparse
import base64
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import kaggle_launch as KL  # noqa: E402

BLENDER_URL = "https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz"

KERNEL = r'''
import base64, gzip, io, os, subprocess, sys, tarfile, hashlib, shutil, time
CODE = "__CODE__"
POSES = "__POSES__"
START, STOP, OUT = __START__, __STOP__, "__OUT__"
R = "/kaggle/working/repo"
os.makedirs(R, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:gz").extractall(R)
def sh(c, **k):
    print("$", c, flush=True); return subprocess.run(c, shell=True, **k)
t0 = time.time()
sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
sh("apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libsm6 libxkbcommon0 libegl1 xz-utils >/dev/null 2>&1; echo apt done")
sh("mkdir -p /tmp/bl && curl -sfL --retry 5 -o /tmp/bl/b.tar.xz __BLENDER_URL__ && tar -xf /tmp/bl/b.tar.xz -C /tmp/bl && ls /tmp/bl")
BL = "/tmp/bl/blender-4.2.3-linux-x64/blender"
sh(f"{BL} --version | head -3")
sh(f"{BL} -b --python-expr 'print(1)' 2>&1 | grep -i hash")
poses = f"{R}/poses.json"
open(poses, "wb").write(gzip.decompress(base64.b64decode(POSES)))
print("poses sha256", hashlib.sha256(open(poses, "rb").read()).hexdigest(), flush=True)
env = dict(os.environ, PYTHONPATH=f"{R}/src", PYTHONUNBUFFERED="1")
sh("python scripts/fetch_assets.py bistro 2>&1 | tail -6", cwd=R, env=env)
fbx = f"{R}/data/assets/bistro/extracted/Bistro_v5_2/BistroExterior.fbx"
print("fbx exists", os.path.exists(fbx), flush=True)
raw = f"/kaggle/working/raw/{OUT}"
os.makedirs(raw, exist_ok=True)
cmd = (f"{BL} --background --python scripts/blender_export_gbuffer.py -- --gltf {fbx} --material-fixup bistro "
       f"--poses {poses} --out {raw} --final-samples 64 --final-first-only --device __DEVICE__ --start {START} --stop {STOP}")
os.makedirs("/kaggle/working/raw", exist_ok=True)
sh("free -g; df -h /kaggle/working /tmp | cat; ulimit -a | head -20; nproc")
logf = open("/kaggle/working/raw/blender.log", "w")
pr = subprocess.Popen(cmd, shell=True, cwd=R, env=env, stdout=logf, stderr=subprocess.STDOUT)
while pr.poll() is None:
    time.sleep(10)
    n = len(os.listdir(raw))
    mem = subprocess.run("free -m | awk '/^Mem/{print $3\" used MB, \"$7\" avail MB\"}'", shell=True, capture_output=True, text=True).stdout.strip()
    line = f"[hb] {round(time.time() - t0)} s, {n} files, {mem}"
    print(line, flush=True)
    open("/kaggle/working/raw/free.log", "a").write(line + chr(10))
print("blender exit", pr.returncode, flush=True)
txt = open("/kaggle/working/raw/blender.log", errors="replace").read().splitlines()
print(chr(10).join(l for l in txt if l.startswith(("[info]", "[warn]")) or "Error" in l or "Traceback" in l)[-4000:], flush=True)
print("files:", len(os.listdir(raw)), "seconds", round(time.time() - t0), flush=True)
shutil.copy(poses, f"/kaggle/working/raw/{OUT}_poses.json")
shutil.rmtree(R, ignore_errors=True)
shutil.rmtree("/tmp/bl", ignore_errors=True)
'''



KERNEL_SCAN_TAIL = r"""
raw = "/kaggle/working/raw"
os.makedirs(raw, exist_ok=True)
sh(f"{BL} --background --python scripts/blender_candidate_scan.py -- --scene {fbx} --out {raw}/scan.json "
   f"--avoid -18.46 2.07 4.48 --avoid -34.46 2.07 -51.52 2>&1 | grep -E '^.scan.|Traceback|Error' | tail -30", cwd=R, env=env)
"""

KERNEL_A = r'''
import subprocess
def sh(c):
    print("$", c, flush=True); subprocess.run(c, shell=True)
sh("nvidia-smi; free -g; df -h /kaggle/working /tmp | cat; nproc; uname -a; python --version")
sh("apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libsm6 libxkbcommon0 libegl1 xz-utils >/dev/null 2>&1; echo apt done")
sh("mkdir -p /tmp/bl && curl -sfL --retry 5 -o /tmp/bl/b.tar.xz __BLENDER_URL__ && tar -xf /tmp/bl/b.tar.xz -C /tmp/bl && echo extracted")
sh("/tmp/bl/blender-4.2.3-linux-x64/blender --version | head -3; /tmp/bl/blender-4.2.3-linux-x64/blender -b --python-expr 'import bpy;print(bpy.app.version_string)' 2>&1 | tail -3")
sh("free -g")
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push"])
    ap.add_argument("--mode", choices=["render", "test-a", "scan"], default="render")
    ap.add_argument("--device", choices=["CPU", "CUDA"], default="CUDA")
    ap.add_argument("--no-gpu", action="store_true", help="kernel without an accelerator")
    ap.add_argument("--account", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--poses")
    ap.add_argument("--scene-out")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=1)
    a = ap.parse_args()
    user, _ = KL.creds(a.account)
    slug = f"wpr-{a.name}".replace("_", "-").lower()
    d = KL.REPO / "data" / "kaggle" / "kernels" / f"{a.account}_{slug}"
    d.mkdir(parents=True, exist_ok=True)
    if a.mode == "scan":
        head = KERNEL[:KERNEL.index('raw = f"/kaggle/working/raw/{OUT}"')]
        poses_b64 = base64.b64encode(gzip.compress(b"{}")).decode()
        script = ((head + KERNEL_SCAN_TAIL).replace("__CODE__", KL.tarball()).replace("__POSES__", poses_b64)
                  .replace("__START__", "0").replace("__STOP__", "1").replace("__OUT__", "scan")
                  .replace("__BLENDER_URL__", BLENDER_URL).replace("__DEVICE__", "CPU"))
    elif a.mode == "test-a":
        script = KERNEL_A.replace("__BLENDER_URL__", BLENDER_URL)
    else:
        raw = Path(a.poses).read_bytes()
        poses_b64 = base64.b64encode(gzip.compress(raw)).decode()
        script = (KERNEL.replace("__CODE__", KL.tarball()).replace("__POSES__", poses_b64)
                  .replace("__START__", str(a.start)).replace("__STOP__", str(a.stop)).replace("__OUT__", a.scene_out)
                  .replace("__BLENDER_URL__", BLENDER_URL).replace("__DEVICE__", a.device))
    (d / "run.py").write_text(script, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": not a.no_gpu, "enable_internet": True, **({} if a.no_gpu else {"machine_shape": "NvidiaTeslaT4"}),
        "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, indent=1))
    r = KL.kaggle(a.account, "kernels", "push", "-p", str(d))
    print((r.stdout + r.stderr).strip()[-2000:])
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()

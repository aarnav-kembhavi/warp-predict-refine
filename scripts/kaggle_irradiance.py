"""Push a Kaggle CPU kernel that renders irradiance EXRs for a range of frames of a Bistro interior trajectory.
  python scripts/kaggle_irradiance.py --account 1 --name cl-irr-fast_turn --poses data/trajectories/bistro_interior_fast_turn_150.json --scene-out fast_turn --start 0 --stop 150
Built from scripts/kaggle_render.KERNEL by string replacement: interior fbx, scripts/blender_irradiance.py, CPU only (no GPU)."""
import argparse, base64, gzip, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import kaggle_launch as KL  # noqa: E402
import kaggle_render as KR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--account", type=int, required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--poses", required=True)
ap.add_argument("--scene-out", required=True)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--stop", type=int, default=150)
ap.add_argument("--spp", type=int, default=32)
a = ap.parse_args()
user, _ = KL.creds(a.account)
slug = f"wpr-{a.name}".replace("_", "-").lower()
d = KL.REPO / "data" / "kaggle" / "kernels" / f"{a.account}_{slug}"
d.mkdir(parents=True, exist_ok=True)
poses_b64 = base64.b64encode(gzip.compress(Path(a.poses).read_bytes())).decode()
k = KR.KERNEL
assert "--final-samples 64 --final-first-only --device __DEVICE__" in k and "BistroExterior.fbx" in k
k = (k.replace("--final-samples 64 --final-first-only --device __DEVICE__", f"--spp {a.spp}")
      .replace("BistroExterior.fbx", "BistroInterior.fbx").replace("blender_export_gbuffer.py", "blender_irradiance.py"))
script = (k.replace("__CODE__", KL.tarball()).replace("__POSES__", poses_b64).replace("__START__", str(a.start))
          .replace("__STOP__", str(a.stop)).replace("__OUT__", a.scene_out).replace("__BLENDER_URL__", KR.BLENDER_URL))
(d / "run.py").write_text(script, encoding="utf-8")
(d / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
    "is_private": True, "enable_gpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
    "kernel_sources": []}, indent=1))
r = KL.kaggle(a.account, "kernels", "push", "-p", str(d))
print((r.stdout + r.stderr).strip()[-1500:])

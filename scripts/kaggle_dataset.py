"""Create a private Kaggle dataset from a local flat directory (one zip, like the earlier wpr-pack datasets; Kaggle unzips it).
python scripts/kaggle_dataset.py --account 1 --slug wpr-cl-irr-fast-turn --dir data/rgbx_irr/fast_turn"""
import argparse, json, os, sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import kaggle_launch as KL  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--account", type=int, required=True); ap.add_argument("--slug", required=True); ap.add_argument("--dir", required=True)
a = ap.parse_args()
user, _ = KL.creds(a.account)
out = KL.REPO / "data" / "kaggle" / f"ds_{a.slug}"
out.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(out / "data.zip", "w", zipfile.ZIP_STORED) as z:
    for f in sorted(Path(a.dir).glob("*.npy")):
        z.write(f, f.name)
(out / "dataset-metadata.json").write_text(json.dumps({"title": a.slug, "id": f"{user}/{a.slug}", "licenses": [{"name": "CC-BY-4.0"}]}))
os.chdir(out)
r = KL.kaggle(a.account, "datasets", "create", "-p", ".", "--quiet")
print((r.stdout + r.stderr).strip()[-600:])

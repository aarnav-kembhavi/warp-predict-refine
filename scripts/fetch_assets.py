"""Fetch the third party scene assets into data/assets/ (gitignored). Assets are never committed.

  python scripts/fetch_assets.py [intel_sponza] [bistro] [--list]

For every asset: download (resumable, via curl), record URL, size and SHA-256 in
data/assets/<name>/SOURCE.json, extract, and list every licence/readme file found in the archive
so its text can be checked and copied into docs/ASSETS.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "data" / "assets"

SOURCES = {
    # NOT publishable (conflicting licence header, see docs/ASSETS.md). Fetch only for private checks:
    #   python scripts/fetch_assets.py intel_sponza
    # Intel Graphics Research Samples, "Sponza Base Scene" (3ds Max, USD, glTF, FBX).
    # Page: https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html
    "intel_sponza": {
        "url": "https://cdrdv2.intel.com/v1/dl/getContent/830833",
        "page": "https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html",
        "role": "indoor",
    },
    # Amazon Lumberyard Bistro, NVIDIA ORCA (FBX). The page link redirects to a signed URL.
    "bistro": {
        "url": "https://developer.nvidia.com/bistro",
        "page": "https://developer.nvidia.com/orca/amazon-lumberyard-bistro",
        "role": "outdoor",
    },
}

LICENCE_PATTERN = re.compile(r"(licen[cs]e|copying|readme|attribution|terms|notice|credits)", re.I)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, out: Path) -> str:
    out.parent.mkdir(parents=True, exist_ok=True)
    # -L follows redirects; -C - resumes; -w prints the final URL after redirects.
    final = subprocess.run(
        ["curl", "-fL", "--retry", "5", "-C", "-", "-o", str(out), "-w", "%{url_effective}", url],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=["bistro"], help=f"any of {list(SOURCES)} (default: bistro)")
    ap.add_argument("--list", action="store_true", help="only list licence files of already fetched assets")
    args = ap.parse_args()

    for name in args.names:
        src = SOURCES[name]
        root = ASSETS / name
        archive = root / "_download.zip"
        meta_path = root / "SOURCE.json"
        if not args.list:
            if not meta_path.exists():
                print(f"[{name}] downloading {src['url']}", flush=True)
                final_url = download(src["url"], archive)
                # Do not record the signed query string (it is a short lived token).
                meta = {"name": name, "url": src["url"], "page": src["page"], "resolved_url": final_url.split("?")[0],
                        "bytes": archive.stat().st_size, "sha256": sha256(archive), "role": src["role"]}
                print(f"[{name}] {meta['bytes'] / 1e9:.2f} GB sha256 {meta['sha256'][:16]}...", flush=True)
                if not zipfile.is_zipfile(archive):
                    sys.exit(f"[{name}] download is not a zip archive (login page or expired link?)")
                with zipfile.ZipFile(archive) as z:
                    z.extractall(root / "extracted")
                    meta["n_files"] = len(z.namelist())
                archive.unlink()
                meta_path.write_text(json.dumps(meta, indent=1))
            else:
                print(f"[{name}] already fetched", flush=True)
        files = [p for p in (root / "extracted").rglob("*") if p.is_file()]
        lic = [p for p in files if LICENCE_PATTERN.search(p.name)]
        print(f"[{name}] {len(files)} files; licence/readme candidates:")
        for p in lic:
            print("   ", p.relative_to(root))
        exts = {}
        for p in files:
            exts[p.suffix.lower()] = exts.get(p.suffix.lower(), 0) + 1
        print(f"[{name}] extensions: {dict(sorted(exts.items(), key=lambda x: -x[1])[:12])}")


if __name__ == "__main__":
    main()

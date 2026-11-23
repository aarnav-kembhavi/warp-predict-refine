# CLEANUP_LOG.md: repository cleanup for collaborators (branch `dev`)

Started 2026-11-23 on branch `dev`, cut from `exp/codec-control` (17609a5 plus one log commit). Hard rules followed: no force push, no history rewrite, no remote branch deleted, nothing deleted from disk (files that leave the repo are moved to `C:\PROJECTS\wpr_archive\` with the same relative path), nothing referenced by the paper or results docs removed, no secrets committed.

## 1. Inventory (taken before any change)

- Branch at start: `exp/codec-control`. Uncommitted: one modified `docs/SESSION_LOG.md` (committed first), untracked `paper/main.pdf`, a submodule marker line for `third_party/FrameDiffuser` (gitlink at b39f9af, untouched).
- Local branches (tip): main 56d43c1, exp/measurement-v2 c0b92dc, exp/noise-transport e0627d6, exp/gs-noise-floor 8087a78, exp/cuda-kernels 6d9b530, exp/move1-systems 6d9b530, exp/move2-generality 6d9b530, exp/cuda-raster-draft b21c57c, exp/closeout 7a4112b, exp/results-dump 4ff0378, exp/paper-figs b48ea27, exp/paper-revision 8b0ab46, exp/codec-control 17609a5.
- Remote branches on origin (github.com/aarnav-kembhavi/warp-predict-refine, private): main, exp/measurement-v2, exp/noise-transport, exp/gs-noise-floor, exp/cuda-kernels, exp/move1-systems, exp/move2-generality, exp/cuda-raster-draft, exp/closeout, exp/results-dump, exp/paper-figs, and `track/e/core-evaluation-control` (a collaborator's branch, not touched). Not yet on origin: exp/paper-revision, exp/codec-control (pushed in step 7).
- Sizes: `.git` 40 MB (pack 50 KiB loose objects), `data/` 53 GB, `runs/` 11 GB, `docs/` 19 MB, `paper/` 6 MB, `scripts/` 861 KB, everything else under 1 MB. Tracked files: 276 (scripts 101, docs 69, configs 29, src 25, runs 15 small CSV/JSON of three oracle runs, tests 8, kernels 6, results 4, paper 3).
- Files over 20 MB: tracked: **none** (largest tracked file is `docs/img/gate0_frames.png`, 15.6 MB, referenced by `docs/GATES.md`, kept). Untracked and not ignored: none (only `paper/main.pdf`, 0.4 MB). Ignored big content on disk (kept on disk, never tracked): `data/kaggle` 17 GB (old Kaggle dataset staging copies and generated kernel dirs), `data/seq` 13 GB (G-buffer packs), `data/gbuffers` 10 GB (raw Blender exports), `data/assets` 8 GB (Bistro), `data/bistro_pack.zip` 2.5 GB, `data/gdec` 1.4 GB, other rgbx and raster data under 1 GB each; `runs/kaggle` 8.7 GB (32 files over 20 MB there, all ignored).
- Secret scan (see section 4): nothing found.

## 2. Classification table (decided before any move)

| path | class | reason |
|---|---|---|
| `src/`, `tests/`, `kernels/`, `configs/`, `docs/`, `paper/` (tex, figs, figure scripts), `results/`, `.github/`, `LICENSE`, `THIRD_PARTY.md`, `PLAN.md`, `TEAM_PLAN.md`, `CLAUDE.md`, `FABLE.md`, `pyproject.toml`, `.gitmodules`, `.gitattributes`, `third_party/` (submodule) | KEEP | source, configs, docs, preregistrations, CSVs behind the tables; FABLE.md is cited by docs |
| `scripts/*.py` and `scripts/*.sh` (all except the four below) | KEEP | each produced a cited run directory or is tooling (Kaggle launch, WSL, Blender, rendering); a name not appearing in the docs is not enough to archive it because the run directories they produced are cited |
| `scripts/_t.sh`, `scripts/_t2.sh`, `scripts/_t3.sh` | ARCHIVE | scratch test launchers (418, 199, 739 bytes), no reference in any doc, script or config |
| `scripts/revision_local_ext.sh` | ARCHIVE | local attempt that was stopped by the harness before producing any output; superseded by the Kaggle runs `rev2-ext-*`; no reference |
| `requirements.lock.txt` | KEEP | cited in `docs/ALL_RESULTS.md` section 1.7; note: it is older than the current env (numpy 1.26.4 there, 2.2.6 in the env now); `requirements.txt` is regenerated from the env |
| `runs/` (125 local run dirs, 8.7 GB under `runs/kaggle`) | IGNORE (already) | `runs/` is in `.gitignore`; only 15 small files of three oracle runs (each dir under 1 MB) are tracked and stay tracked (referenced by `docs/CLAIMS.md`) |
| `data/` (53 GB) | IGNORE (already) | in `.gitignore`; stays on disk |
| `.env` | IGNORE (already) | Kaggle accounts and tokens; untracked, never committed; `.env.example` added |
| `paper/main.pdf` | IGNORE (new rule) | LaTeX build output; `paper/*.pdf` and build artefacts added to `.gitignore` |
| `.pytest_cache/`, `__pycache__/` | IGNORE (already) | |
| model weights `*.safetensors *.ckpt *.pt *.pth *.bin *.onnx` | IGNORE (already) | none tracked |
| new rules added to `.gitignore` | IGNORE | `*.gdec`, `*.engine`, `*.plan`, `*.so`, `build/`, LaTeX aux, `paper/*.pdf`, `*.log`, `.env.example` is un-ignored |
| nothing was `git rm --cached`: no weight, frame dump, engine or `.so` file was tracked | n/a | checked with `git ls-files` by extension: py 109, md 39, yaml 32, csv 27, sh 24, png 12 (all under 16 MB, referenced), json 11, txt 5, jpg 2, cu 2 |

Per-run-dir metric files: every run dir under `runs/` is untracked except the three small oracle run dirs (each well under the 5 MB limit), so no run metric file had to be untracked.

## 3. Branches and merges into `dev`

Merges attempted (only clean ones are kept):

| branch | commits not in dev | result |
|---|---|---|
| exp/cuda-raster-draft | 3 | first attempt (before the archive step): CONFLICT modify/delete on `scripts/_t.sh` (deleted on that branch, modified on dev); aborted. Retried after `scripts/_t.sh` was archived: **clean merge**, commit ba67e0d (adds kernels/raster.cu, src/wpr/kernels/raster.py, tests/test_raster.py, docs/RASTER_DRAFT.md and the raster scripts) |
| exp/gs-noise-floor | 5 | CONFLICT in `docs/SESSION_LOG.md` (both sides appended at the end); aborted, not merged. The branch stays on origin and its results are summarised in `docs/ALL_RESULTS.md` section 16; to bring it in, merge it and keep both sides of the SESSION_LOG tail |
| all other exp/* | 0 | already ancestors of dev |

`main` is untouched.


## 4. Secret scan

- `git grep -nIE "(api[_-]?key|token|secret|password|KAGGLE_KEY|hf_[A-Za-z0-9]{20,})"` over the tracked tree: only benign matches (the word "token" in `tokenizer`, `tokenizers==0.22.2` in `requirements.lock.txt`, a comment in `scripts/fetch_assets.py` about a short lived signed URL, `env.pop("KAGGLE_KEY")` in `scripts/kaggle_launch.py`, and the audit script and its report `docs/PUBLIC_AUDIT.md`). No credential value.
- History (all 123 commits): no file ever added with a name like `.env`, `kaggle.json`, token, secret, credential, pem or id_rsa; no commit contains `hf_...` (30+ chars), `KGAT_...`, `ghp_...` or a 32 hex `"key"` string. **No secret is in git history, so nothing to rotate.**
- Untracked / ignored: `.env` (7 lines: Kaggle usernames and API tokens for three accounts, one old token `KAGGLE3_API_TOKEN_PREVIOUS`) is ignored and untracked and stays only on disk. `.env.example` (placeholders) is tracked. `data/kaggle/` (ignored) holds generated kernel directories that contain code tarballs, not tokens; it was not scanned for secrets in detail because it is never tracked.
- ROTATE THIS KEY: none required by the repository history. Recommendation only: the account tokens in `.env` were printed to no log, but `KAGGLE3_API_TOKEN_PREVIOUS` is an old token and can be revoked on kaggle.com if it is no longer needed.

## 5. Fresh clone check (step 5)

- `git clone --branch dev` of the local repo into `/tmp/wpr_check` inside WSL, submodule `third_party/FrameDiffuser` initialised (b39f9af), venv `/tmp/wpr_check_venv` with `--system-site-packages` over the existing conda env python 3.10 (a from scratch `pip install -r requirements.txt` would download about 5 GB for torch and CUDA wheels; the C: drive had 3.4 GB free, so the venv reuses the installed packages: this verifies that `requirements.txt` is consistent with the working environment, not that it installs on a bare machine).
- `pip install -r requirements.txt` and `pip install -e . --no-deps`: no errors (all requirements already satisfied at the pinned versions).
- Imports (18 modules: `wpr`, `config`, `runlog`, `seqio`, raster camera and gbuffer_io, reproject, gtaa_ref, eval metrics/references/flicker, diffusion fd_wrapper/methods/sequence/noise_transport/gdec, kernels ops and raster): all OK.
- `pytest -m "not gpu"` with the project's CUDA environment (`scripts/wsl_cuda_env.sh`: nvcc 12.1 from conda env `gs`, ninja from env `wpr`): all passed, no failures. A first run without that environment failed `tests/test_kernels.py` and `tests/test_raster.py` only because ninja and nvcc were not on the venv PATH ("Ninja is required"), and `tests/test_env.py` failed once because I had hidden the GPU myself; neither is a code problem. No import path was broken by the cleanup, so no fix was needed.
- Smoke test with weights (one frame): **skipped**; it needs the FrameDiffuser and SD 1.5 weights in `~/wpr_models` and about 5 GB of GPU memory, and the GPU was in use by a running local job (jobs had been killed by low host memory several times).

## 6. Commits (logical pieces)

1. Cleanup 1/5 (473b914): .gitignore additions (`*.gdec`, `*.engine`, `*.plan`, `*.so`, `build/`, `*.log`, LaTeX output, `paper/*.pdf`, `!.env.example`), `.env.example`, this log (inventory + classification).
2. Cleanup 2/5 (965dae7): archive moves.
3. Merge of exp/cuda-raster-draft (ba67e0d), clean.
4. Cleanup 3/5 (cf6c9c7): README, pinned `requirements.txt`, `requirements-extra.txt`, `NOTES_FOR_COLLABORATOR.md`.
5. Cleanup 4/5 (81b98c3): merges, secret scan, fresh clone check log.
6. Codec control (9ed13b5): final E7 to E9 results and claims table (exp/codec-control and dev both at this commit before this section was added).

## 7. Push

`git push -u origin dev`, then `git push origin exp/paper-revision exp/codec-control`, no force. New on origin: `dev`, `exp/paper-revision`, `exp/codec-control`. `main` untouched (local and origin both 56d43c1). No remote branch deleted, no history rewritten.

## 8. Final report

- **Archived** (moved to `../wpr_archive/scripts/`, same relative path, nothing deleted): `scripts/_t.sh`, `_t2.sh`, `_t3.sh`, `scripts/revision_local_ext.sh`.
- **Untracked (git rm --cached):** none needed; all IGNORE items were already untracked. `paper/main.pdf` is now ignored.
- **Secrets:** none in tree or history; nothing to rotate (section 4). `.env` stays local only.
- **Skipped merges:** `exp/gs-noise-floor` (conflict in `docs/SESSION_LOG.md`, aborted). Also `exp/closeout`, `exp/measurement-v2`, `exp/move*`, `exp/noise-transport`, `exp/cuda-kernels`, `exp/results-dump`, `exp/paper-figs` were already contained in the dev lineage (see section 3).
- **Sizes:** local `.git` 40 MB; fresh clone of origin/dev (without submodule) 58 MB total, `.git` 33 MB, 284 tracked files.
- **Fresh clone check:** imports of 18 modules OK, `pytest -m "not gpu"` all passed (with the project CUDA env); weights smoke test skipped (no GPU headroom; see section 5).
- **Clone command:**
  `git clone --recurse-submodules https://github.com/aarnav-kembhavi/warp-predict-refine.git && cd warp-predict-refine && git checkout dev`

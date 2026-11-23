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
| exp/cuda-raster-draft | 3 | first attempt (before the archive step): CONFLICT modify/delete on `scripts/_t.sh` (deleted on that branch, modified on dev); aborted. Retried after `scripts/_t.sh` was archived (see section 6) |
| exp/gs-noise-floor | 5 | CONFLICT in `docs/SESSION_LOG.md` (both sides appended at the end); aborted, not merged. The branch stays on origin and its results are summarised in `docs/ALL_RESULTS.md` section 16; to bring it in, merge it and keep both sides of the SESSION_LOG tail |
| all other exp/* | 0 | already ancestors of dev |

`main` is untouched.

(Sections 4 to 8 are appended below as the steps complete.)

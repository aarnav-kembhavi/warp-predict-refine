# PUBLIC_AUDIT.md: read only audit of the git history before going public

Run 2026-11-12 04:30 with `scripts/audit_history.sh`, over all commits from `f997fc2` to `dad5117`
(8 commits; later commits from tonight are not covered and need a rerun before going public).
**Nothing in the history was changed.** The repo stays private until the human says "go public".

## Findings

| Check | Result |
|---|---|
| Tokens / keys (GitHub, Hugging Face, AWS, OpenAI-style, private key blocks, "password", "secret", "api key") | **None.** The only matches are the search patterns inside `scripts/audit_history.sh` itself. |
| Email addresses in any committed file | **None.** |
| Commit author / committer | `aarnav-kembhavi <151929000+aarnav-kembhavi@users.noreply.github.com>` on every commit. This is the GitHub noreply address; no private email. Commit messages carry a `Co-Authored-By: Claude ... <noreply@anthropic.com>` line. |
| Weights, checkpoints (`.safetensors`, `.ckpt`, `.pt`, `.pth`, `.bin`) | **None** in any commit. |
| Assets / datasets (`.gltf`, `.glb`, `.fbx`, `.usd`, `.exr`, `.npy`, archives) | **None** in any commit. |
| Large files (over 500 kB) | **One:** `docs/img/gate0_frames.png`, 9,188,430 bytes, added in `b5994f1`. |
| Rendered images of third party assets | **One:** the same `docs/img/gate0_frames.png`, a render of **Crytek Sponza** (Cryengine Limited License, not clearly permissive, see `docs/ASSETS.md`). |
| Personal paths | None of the form `C:\Users\<name>` or `/home/<name>`. `docs/CONVENTIONS.md` contains the placeholder `C:\Users\<user>\.wslconfig`. |
| Usernames / names | The GitHub handle `aarnav-kembhavi` in `.github/CODEOWNERS` (needed for it to work), and the first name "Aarnav" in `TEAM_PLAN.md` Section 2 (written by the human). |
| Machine specific temp paths | None outside the audit script's own pattern list. |
| Submodule | `third_party/FrameDiffuser` at `b39f9af` (public MIT repo). Only the pointer is committed. |
| Hardware details | `docs/HARDWARE.md` and `PLAN.md` name the laptop model (Lenovo Legion 5, RTX 3070). Not sensitive, listed for completeness. |

## Actions needed before going public (each waits for the human)

1. **Remove the Crytek render from the history.** It is a single file in a single commit, `b5994f1`. Options:
   - **Rewrite history** to drop the blob from `b5994f1` (for example `git filter-repo --path docs/img/gate0_frames.png --invert-paths`, then re-add the new Bistro based image in a fresh commit). This changes every commit hash from `b5994f1` on. If the private GitHub repo was already pushed, it needs a force push.
   - Or start the public repo from a fresh squashed snapshot of the current tree (keeps the private repo's history as is).
   - Not done tonight: rewriting history and force pushing are forbidden tonight.
2. Replace the two CODEOWNERS TODO handles (Track E, Track G) once known.
3. Decide whether "Aarnav" in `TEAM_PLAN.md` stays (it is the human's own name, written by them).
4. **Rerun `scripts/audit_history.sh`** right before switching visibility, because commits after `dad5117` are not covered here.

## Not covered by this audit

- The `runs/` and `data/` folders: gitignored and never committed (confirmed: no paths from them appear in the history).
- Content of the FrameDiffuser submodule: a third party public repo, not ours.

# ASSETS.md

Scene assets used by the project. **Assets are never committed.** `scripts/fetch_assets.py` downloads
them into `data/assets/` (gitignored) and records the URL, size and SHA-256 in
`data/assets/<name>/SOURCE.json`. Licence text below was read from the files inside the downloaded
archives on 2026-11-12, not from web pages.

Rule: a render of an asset may appear in a public document (repo, report, paper, video) only if the
asset's row below says **publishable: yes**, and the stated attribution goes with it.

## Summary

| Asset | Role | Licence (as found in the archive) | Publishable renders | Used |
|---|---|---|---|---|
| Amazon Lumberyard Bistro v5.2, **interior** | indoor scene, standard sequence pack | CC BY 4.0 (`LICENSE.txt`) | **yes**, with attribution | yes |
| Amazon Lumberyard Bistro v5.2, **exterior** | outdoor scene | CC BY 4.0 (same archive) | **yes**, with attribution | yes |
| Intel Sponza 2022 (base scene) | candidate indoor scene | conflicting: restrictive header plus CC BY 4.0 text | **not clearly**, so treated as **no** | no |
| Crytek Sponza (Khronos glTF-Sample-Assets) | Phase 0 scene | Cryengine Limited License Agreement | **no** (not clearly permissive) | Phase 0 only; retired |

## Amazon Lumberyard Bistro

- Source page: https://developer.nvidia.com/orca/amazon-lumberyard-bistro (NVIDIA Open Research Content Archive).
- Download: `https://developer.nvidia.com/bistro`, which redirects to `Bistro_v5_2.zip`. 894,377,473 bytes, SHA-256 `0d50e3c724c6c5da19f8eb99ad3f53e36fec37ffa2df9621f9ccf0603f3934e1`.
- Contents: `BistroInterior.fbx`, `BistroInterior_Wine.fbx`, `BistroExterior.fbx`, 622 DDS textures, `san_giuseppe_bridge_4k.hdr`, `LICENSE.txt`, `README.txt`, `CHANGELOG.txt`.
- **Licence:** `Bistro_v5_2/LICENSE.txt` is the complete, unmodified text of the *Creative Commons Attribution 4.0 International Public License*, with no added terms. Its Section 2(a)(1) grants the right to "reproduce and Share the Licensed Material" and to "produce, reproduce, and Share Adapted Material". Renders are Adapted Material and may be shared, subject to the attribution conditions of Section 3(a).
- **Required attribution** (the form given in `Bistro_v5_2/README.txt`, "How to cite use of this asset"):

  ```
  @misc{ORCAAmazonBistro,
   title = {Amazon Lumberyard Bistro, Open Research Content Archive (ORCA)},
   author = {Amazon Lumberyard},
   year = {2017},
   month = {July},
   note = {\small \texttt{http://developer.nvidia.com/orca/amazon-lumberyard-bistro}},
   url = {http://developer.nvidia.com/orca/amazon-lumberyard-bistro}
  }
  ```

  Short form for figure captions and the README: *"Amazon Lumberyard Bistro, Open Research Content Archive (ORCA), CC BY 4.0. Rendered and modified by the warp-predict-refine authors."* CC BY 4.0 Section 3(a)(1)(B) requires saying that the material was modified. Our renders change materials (see below) and are repainted by a diffusion model.
- The environment map `san_giuseppe_bridge_4k.hdr` comes from hdrihaven.com (README.txt). Poly Haven assets are CC0, but this file's own licence was not checked here. We do not use it: our lighting is a sun plus a constant sky colour.
- Modifications we make on import (`scripts/blender_export_gbuffer.py --material-fixup bistro`):
  - The `_Specular` texture (README: R occlusion, G roughness, B metalness) is rewired so G drives Roughness and B drives Metallic.
  - DirectX normal maps get their green channel flipped.
  - Textures are set to Non-Color where they hold data.
  - Scale: the FBX imports at metre scale. Interior bounds (our world frame, +Y up): x -2.06 to 13.56, y 0.23 to 7.51, z -13.94 to 5.47.
- The exterior needs more than 8 GB of RAM in Blender (it was OOM killed under the 8 GB WSL cap).

## Intel Sponza 2022

- Source page: https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html, "Sponza Base Scene".
- Download: `https://cdrdv2.intel.com/v1/dl/getContent/830833`, 3.99 GB (SHA-256 starts `b8bb853884ab1566`).
- **Licence file** `main_sponza/credits_license.txt` begins:

  > Sponza 2022 Scene commissioned by Frank Meinl, sponsored by Anton Kaplanyan.
  >
  > For personal use and educational use. Limited commercial use for marketing and print purposes.

  It then gives a BibTeX citation request and credits, and then the full text of CC BY 4.0.
- The header line reads as a use restriction ("personal use and educational use", "limited commercial use"), while CC BY 4.0 forbids no use. The two conflict, and the file does not say which governs. Intel's site wide Terms of Use, section 6.4, also limit content use to editorial and educational purposes unless a sample's own terms apply (web page, read 2026-11-12).
- **Decision: not clearly permissive, so not used for anything that could be published.** It can stay in local `data/` for private checks, or be deleted. It could be reconsidered if Intel confirms the licence in writing.

## Crytek Sponza (Phase 0 only)

- Khronos `glTF-Sample-Assets/Models/Sponza`, commit `8f492390ddc7a2ae221a1369ef560589cf8c70fb`. The model's README states: "(c) 2016, Crytek. [Cryengine Limited License Agreement]".
- Used for all Phase 0 runs (`runs/2026-11-11_*`, `runs/2026-11-12_030425_p0_input_sensitivity`). Those runs are local only.
- **Renders of it must not be published.** The Phase 0 evidence image that was committed (`docs/img/gate0_frames.png` in commit `b5994f1`) is a render of this scene. See `docs/GATES.md` and the repo audit for how it leaves the history.

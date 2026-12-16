# Direct3D-V3 for ComfyUI — AMD ROCm fork

Turns a coarse 3D mesh into a detailed mesh with
[Direct3D-V3](https://huggingface.co/wushuang98/Direct3D-V3) inside ComfyUI.

This repository is a fork of
[Mstafa-awad/Direct3D-V3_Comfyui_Nodes](https://github.com/Mstafa-awad/Direct3D-V3_Comfyui_Nodes)
(the original Windows/NVIDIA INT8 SuperFast node by Mostafa Awad, `@MostAadTech`) that adds **AMD Radeon / ROCm
support** on Windows. The extracted, patched node source is in
[`ComfyUI-Direct3D-V3/`](./ComfyUI-Direct3D-V3/); the original CUDA zips are kept unchanged next to it. Fork
changes are listed first; the original upstream documentation follows below.

## Changes in this fork

- **ROCm worker support** (`worker.py`, `nodes.py`): the worker no longer imports the CUDA-only `cudavoxelize`
  extension at start-up, accepts a ROCm PyTorch build, logs the backend (`ROCm/HIP ...`) and falls back from
  `cudnn_fp16` to the efficient path. If no `.runtime` folder exists, the node runs `worker.py` with ComfyUI's own
  Python when it has GPU torch (CUDA or ROCm), so the existing ROCm venv is used; `DIRECT3D_V3_PYTHON` can override
  the interpreter.
- **Pure-PyTorch patch voxelizer** (`vendor/Direct3D-V3/direct3d/utils/voxelization.py`): on ROCm the CUDA
  extensions (`_d3patch_sm120.occupied` for `sparse`, `cudavoxelize.voxelize` for `dense`) are not usable. Both
  backends now route to a vectorized PyTorch SAT triangle-vs-patch kernel that aims to mark the same one-voxel-dilated
  patch set. It is conservative; exact patch-count parity with the CUDA kernel was not measured.
- **Optional SageAttention ROCm attention** (`flash_sdpa_compat.py`): when `sageattention-rocm` is installed and
  `torch.version.hip` is set, the three helpers used by Direct3D (`flash_attn_varlen_qkvpacked_func`,
  `flash_attn_qkvpacked_func`, `flash_attn_varlen_kvpacked_func`) call `sageattn(..., tensor_layout="NHD")` for the
  tested head_dim 96, fp16/bf16 inputs (the code accepts fp16/bf16 with head_dim ≤ 256); otherwise they use PyTorch
  SDPA. Set `DIRECT3D_V3_ATTENTION=sdpa` to force SDPA. If SageAttention is missing or raises, the helper falls back to
  SDPA with a log line.
- **NVIDIA-tuned acceleration disabled on ROCm** (`accel/__init__.py`): the bundled Triton/INT8 kernels and
  CUDA capability checks target SM80+/RTX; on ROCm `accel_mode` (`speed`) resolves to `off` with a log message. The
  optional SageAttention path in `flash_sdpa_compat.py` remains available when installed; on the 512 test it was
  nearly tied with the AOTriton SDPA fallback (12.70 s vs 12.24 s sampling; see below).
- **DINOv3 encoder compatibility** (`vendor/Direct3D-V3/direct3d/models/image_encoder.py`): uses `rope_embeddings`
  on transformers 4.x and `rotary_emb` on transformers 5.x (tested with transformers 5.27.1).
- **ROCm SDPA and large-output fixes** (`worker.py`, `vendor/Direct3D-V3/direct3d/models/decoder.py`): the worker
  sets `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` before torch is imported so PyTorch uses its AOTriton
  flash/memory-efficient SDPA kernels for the DINOv3 encoder (1536 encoding: 8.58 s, 2.07 GiB peak, instead of the
  math fallback's 59.11 s and 16.3 GiB peak (16,677 MiB allocated)). `DecoderFinalLayer` runs norm + linear in 2,048-patch chunks above
  16,384 patches because a single 28M-row rocBLAS GEMM at 1536 failed with `HIPBLAS_STATUS_INTERNAL_ERROR`.
- **Hole-filling fallback** (`vendor/Direct3D-V3/direct3d/utils/fill_holes.py`, `worker.py`): `fillhole_cpp` is a
  CUDA extension that is not included in the distributed zip. When it is missing, closed boundary loops are
  triangulated in Python (`_fill_holes_loops`, fan per loop). The worker keeps the upstream default
  `fill_holes=False`, and now accepts `"fill_holes": true` in its job config or `DIRECT3D_V3_FILL_HOLES=1`.
- **AMD model downloader** ([`setup_amd.py`](./ComfyUI-Direct3D-V3/setup_amd.py)): downloads the INT8 stage
  checkpoints from `MostAadTech/Direct3D-V3-INT8` and the DINOv3 ViT-H+ image encoder from the ungated mirror
  `bschooled/dinov3-vith16plus-pretrain-lvd1689m` into `ComfyUI-Direct3D-V3/models/Direct3D-V3/`, without changing
  any installed Python packages.

## Tested environment

| Component | Version |
| --- | --- |
| OS | Windows 11 |
| GPU | AMD Radeon RX 7800 XT 16 GB (RDNA 3, `gfx1101`) |
| Python | 3.12.10 |
| PyTorch | 2.15.0+rocm10.2.0 (HIP 7.17.26434) |
| torchvision | 0.29.2+rocm10.2.0 |
| ComfyUI | 0.49.0 (run with the ROCm venv above) |
| transformers / safetensors | 5.27.1 / 0.8.0 |
| Optional SageAttention stack | `sageattention-rocm==2.2.0.post2`, `triton-windows==3.9.0.post30`, `rocm-sdk-devel==10.2.0` |
| Geometry weights | `MostAadTech/Direct3D-V3-INT8` `shape_transformers_512`, `shape_transformers_1024` and `shape_transformers_1536` (1.40 GB each) |
| Image encoder | `bschooled/dinov3-vith16plus-pretrain-lvd1689m` (`model.safetensors`, 3.36 GB) |

All three stages (512, 1024, 1536) were downloaded and executed in this fork, along with the feature paths listed
below and meshes up to 135,304 patches. Still untested: the CUDA/NVIDIA path and the items listed under ROCm
limitations. The DINOv3 encoder mirror is an unofficial copy of Meta's gated
`facebook/dinov3-vith16plus-pretrain-lvd1689m`; the DINOv3 License applies — review it before use. The fork and
upstream node code are MIT (see [LICENSE](./LICENSE)); the model weights have their own licences.

## Install on AMD ROCm (Windows)

The tested path uses an existing ComfyUI virtual environment with a ROCm PyTorch build (Python 3.12,
AMD ROCm 10.2 wheels, ComfyUI requirements installed with torch pinned). No `.runtime` folder is created.

1. **Check the GPU from the ComfyUI Python:**

   ```powershell
   python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not found')"
   ```

   Expected in the tested environment: `2.15.0+rocm10.2.0 7.17.26434 True AMD  Radeon RX 7800 XT`.

2. **Copy the patched node folder** from this repository into ComfyUI's `custom_nodes` directory:

   ```powershell
   git clone https://github.com/DohmBoy64Bit/Direct3D-V3_Comfyui_Nodes_AMD.git
   Copy-Item -Recurse Direct3D-V3_Comfyui_Nodes_AMD\ComfyUI-Direct3D-V3 ComfyUI\custom_nodes\ComfyUI-Direct3D-V3
   ```

   Run the `Copy-Item` command from the folder that contains both the cloned repository and ComfyUI's `ComfyUI`
   folder (or adjust the destination path). Do **not** run `setup.cmd` / `setup_windows.py` on AMD: they create a
   CUDA `.runtime` venv and download CUDA PyTorch. For the worker interpreter, the patched node checks
   `DIRECT3D_V3_PYTHON`, then `.runtime`, then ComfyUI's own Python; with no `.runtime` folder it uses the ROCm venv.

3. **Python dependencies.** The node needs `numpy<3`, `Pillow>=10`, `trimesh>=4`, `transformers`, `safetensors`,
   `scikit-image`, `timm`, `kornia`, `einops`, `psutil` and `huggingface_hub` (tested with transformers 5.27.1 and
   huggingface_hub 2.7.0). In the tested ComfyUI ROCm venv these were already installed by the VecShape setup. If a
   package is missing, install it into the same venv with `torch`/`torchvision` pinned so pip does not replace the
   ROCm wheels. Do **not** install `requirements-windows.txt` blindly: upstream pins `transformers==4.57.6` and
   `huggingface-hub==0.36.2`, which would downgrade the tested environment (the fork's encoder patch supports both
   transformers 4.x and 5.x). `pyfqmr` is optional, used only by direct pipeline calls that ask for mesh
   simplification; the node worker passes `target_faces=None`.

4. **Optional — SageAttention ROCm.** Without it the node uses PyTorch SDPA and works. For the attention speed-up
   tested below:

   ```powershell
   python -m pip install "triton-windows>=3.9,<3.10"
   python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm-sdk-devel==10.2.0"
   python -m pip install --no-deps "sageattention-rocm==2.2.0.post2"
   ```

   These do not replace PyTorch. The worker log shows `INFO Attention accelerator: SageAttention (ROCm)` when active;
   `DIRECT3D_V3_ATTENTION=sdpa` forces the SDPA fallback. The first RDNA3 SageAttention call compiles the native
   `gfx11` kernel with hipRTC (about 23 s once, cached).

5. **Download the models** into `ComfyUI-Direct3D-V3/models/Direct3D-V3/` with the included helper (run from
   the node folder with the ComfyUI Python):

   ```powershell
   python setup_amd.py --stages 512     # quick preview: 512 stage only (tested)
   python setup_amd.py                  # default: 1536 stage only (tested)
   python setup_amd.py --stages all     # 512 + 1024 + 1536 stages (all tested)
   ```

   The helper downloads from `MostAadTech/Direct3D-V3-INT8` (INT8 stage checkpoints, 1.40 GB each) and
   `bschooled/dinov3-vith16plus-pretrain-lvd1689m` (DINOv3 ViT-H+ encoder, 3.36 GB) into the expected layout:
   `config.json`, `model_index.json`, `shape_transformers_<stage>/{config.json,model.safetensors}` and
   `image_encoder/{config.json,model.safetensors,preprocessor_config.json}`. In the validation run the same files (stages 512, 1024 and 1536 plus the encoder)
   were fetched directly from those repositories' URLs; the helper itself was syntax-checked and `--help` checked.

6. **Restart ComfyUI** and search for **Direct3D-V3 Refine**. Feed a coarse mesh (`MESH`), the same image, and either
   an RGBA image with alpha (alpha not all 255) or a foreground `mask` (white = object), which the node converts to an
   RGBA alpha so the worker skips its own BiRefNet download. Set `resolution` to a stage you downloaded. No speed
   setting is needed on ROCm: `accel_mode`/`speed` modes resolve to `off` automatically with a log line.

## Measured on RX 7800 XT (this fork)

### Stage 512 (preview)

Test input: an 8,000-triangle simplified humanoid coarse mesh (3,990 vertices) with the matching 1024×1024 RGB
reference image, `resolution=512`, `steps=8`, `guidance=4.0`, `seed=0`, `max_tokens=6000`,
`token_fit=preserve_scale`, `dtype=fp16`, `accel_mode=lossless` (effective `off` on ROCm), `attention_backend=efficient`.

| Phase | Time | Peak GPU allocation | Notes |
| --- | ---: | ---: | --- |
| Sparse patch voxelization (pure PyTorch fallback) | 0.73 s | 65 MiB | 5,378 patches from 8,000 triangles |
| Load / encode image (DINOv3 ViT-H+ streamed to GPU) | 1.34 s + 7.28 s | 1.60 / 1.79 GiB | 20 heads, 32 layers, image size 512 |
| Load INT8 stage 512 to GPU | 0.89 s | 2.59 GiB | w8g32 dequantized to FP16 on load |
| Sampling, 8 steps with CFG, SageAttention | 12.22 s | 2.62 GiB | ~1.53 s/step average; includes first-call warm-up |
| Sparse marching cubes | 0.22 s | 197 MiB | 353,394 vertices, 706,697 triangles |
| ComfyUI prompt total (BiRefNet mask + worker) | 32.87 s | — | legacy `Direct3DRefineFileClean` node, output GLB 12.7 MB |

- **SDPA fallback comparison** (same input/flags, `DIRECT3D_V3_ATTENTION=sdpa`): the table above is the initial run
  before the worker enabled AOTriton; after AOTriton was enabled, matched runs gave sampling **12.24 s** with SDPA vs
  **12.70 s** with SageAttention on this 512 preview mesh (essentially tied; the pre-AOTriton SDPA run measured
  19.95 s). Outputs: 353,366 vertices / 706,620 triangles (SDPA) vs 353,453 / 706,807 (SageAttention) — the small
  change from the table above is from the DINOv3 encoder using the AOTriton kernel.
- **Modern node check:** `Direct3DV3Refine.refine` was called directly with a 4-step run: 24.9 s total, returned a
  `MESH` with 344,110 vertices / 688,143 triangles and wrote a GLB. The end-to-end ComfyUI graph test used the legacy
  `Direct3DRefineFileClean` node, which shares the same `_launch`/worker path.

### Stage 1024

Same coarse mesh/image, `resolution=1024`, `steps=8`, `guidance=4.0`, `seed=0`, `max_tokens=30000`,
`dtype=fp16`, `accel_mode=lossless` (effective `off`), `attention_backend=efficient` (SageAttention active). An
initial run with `max_tokens=6000` stopped as designed with the `preserve_scale` error (needs 22,943 tokens).

| Phase | Time | Peak GPU allocation | Notes |
| --- | ---: | ---: | --- |
| Sparse patch voxelization (pure PyTorch fallback) | 0.76 s | 93 MiB | 22,943 patches from 8,000 triangles |
| Load / encode image (DINOv3 ViT-H+ at image size 1024) | 1.31 s + 8.18 s | 1.60 / 1.79 GiB | 4,101 tokens; AOTriton SDPA |
| Load INT8 stage 1024 to GPU | 0.85 s | 2.65 GiB | w8g32 dequantized to FP16 on load |
| Sampling, 8 steps with CFG, SageAttention | 50.84 s | 3.36 GiB | ~6.4 s/step |
| Sparse marching cubes | 0.29 s | 817 MiB | 1,460,060 vertices, 2,920,887 triangles |

### Stage 1536 (default resolution)

Same 8,000-triangle coarse mesh and reference image, `resolution=1536`, `steps=8`, `guidance=4.0`, `seed=0`,
`max_tokens=100000` (54,661 patches accepted, no shrink), `dtype=fp16`, `accel_mode=lossless` (effective `off`),
`attention_backend=efficient` (SageAttention active).

| Phase | Time | Peak GPU allocation | Notes |
| --- | ---: | ---: | --- |
| Sparse patch voxelization (pure PyTorch fallback) | 0.75 s | 157 MiB | 54,661 patches from 8,000 triangles |
| Load / encode image (DINOv3 ViT-H+ at image size 1536) | 1.32 s + 8.58 s | 1.61 / 2.07 GiB | 9,221 tokens; AOTriton SDPA enabled by the worker |
| Load INT8 stage 1536 to GPU | 0.79 s | 2.75 GiB | w8g32 dequantized to FP16 on load |
| Sampling, 8 steps with CFG, SageAttention | 145.39 s | 4.77 GiB | ~18.2 s/step average; a 1-step smoke run took 10.46 s |
| Sparse marching cubes | 0.49 s | 1.86 GiB | 3,229,276 vertices, 6,458,702 triangles |
| GLB serialization | 0.35 s | — | 116 MB GLB |

A 1-step 1536 run with `max_tokens=150000` (the default cap) also completed (encode 8.55 s, sample 10.88 s,
marching cubes 0.45 s): 54,661 accepted patches, 3,010,120 vertices / 6,020,240 triangles. All three stages work on ROCm; the 1536 run used 54,661 patches, below the 150k
patch default cap. These numbers are not a like-for-like comparison with the upstream RTX 5050 benchmark.

### Feature tests on ROCm (512 preview mesh unless noted, 2–4 steps)

All runs below exited 0 with the rough RGBA test image; each was checked with the same mesh inspection as above.

| Feature | Config | Time notes | Output vertices / triangles | Volume / area | Watertight / winding |
| --- | --- | --- | ---: | ---: | --- |
| bf16 dtype | `dtype=bf16`, 2 steps | encode 11.14 s, sample 4.60 s | 329,296 / 658,595 | 0.016604 / 0.873995 | False / True |
| Sharp edges (dual contouring) | `surface_extraction=dual_contouring`, 4 steps | sample 6.37 s, DC 0.38 s | 343,244 / 687,958 | 0.016518 / 0.910603 | False / True |
| APG guidance | `guidance_mode=apg`, `apg_eta=0.5`, 4 steps | sample 6.30 s | 344,304 / 688,491 | 0.016518 / 0.909677 | False / True |
| FDG guidance | `guidance_mode=fdg`, `fdg_high_scale=6`, 4 steps | sample 6.29 s | 347,844 / 695,620 | 0.016513 / 0.918149 | False / True |
| Skip guidance last steps | `cfg_skip_last_steps=1`, 3 steps | sample 3.81 s | 334,315 / 668,561 | 0.016570 / 0.886710 | False / True |
| Multiview (2 extra views, facing) | back mirrored copy + left front copy, `share_uncond=false`, 2 steps | sample 7.53 s | 329,798 / 659,596 | 0.016640 / 0.874240 | False / True |
| Multiview fast (shared uncond) | back view, `share_uncond=true`, 1 step | sample 2.32 s | 317,906 / 635,815 | 0.016552 / 0.848993 | False / True |
| Shrink to fit | `max_tokens=4000`, `token_fit=shrink_to_fit`, 1 step | 14 iterations, scale 0.868746, 3,932 tokens, vox 1.11 s | 237,610 / 475,220 | 0.010895 / 0.634033 | True / True |
| Block streaming (forced) | `DIRECT3D_V3_STREAM_BLOCKS=1`, 1 step | block_stream=True, 2,113.0 MiB CPU / 129.1 MiB GPU staging, sample 2.08 s | 318,418 / 636,843 | 0.016539 / 0.850904 | False / True |
| 150k `max_tokens` cap | 1536 stage, 1 step, `max_tokens=150000` | 54,661 patches, encode 8.55 s, sample 10.88 s | 3,010,120 / 6,020,240 | — | — |

### Mesh inspection (same checks as the VecShape fork)

Loaded with trimesh (`process=False`). The humanoid outputs in this table are `watertight=False` because the worker
calls `sparse_mc_infer(..., fill_holes=False)` by default; `is_winding_consistent=True` for all inspected outputs.
Other outputs can be watertight when their boundary happens to close (for example the 1024 bf16 whale mesh) or when
`fill_holes` is enabled. Volume is the signed surface volume (informational on open meshes).

| Mesh | Vertices | Faces | Watertight | Winding | Volume | Area | Centroid | Bounds min → max | Extents |
| --- | ---: | ---: | --- | --- | ---: | ---: | --- | --- | --- |
| Coarse input | 3,990 | 8,000 | False | True | 0.145207 | 4.012891 | [0.00241, -0.08926, 0.00219] | [-0.3934, -1.0001, -0.2201] → [0.3932, 1.0003, 0.2308] | 0.7866 × 2.0003 × 0.4509 |
| 512 SDPA | 353,366 | 706,620 | False | True | 0.016461 | 0.937883 | [0.00324, -0.03844, -0.00011] | [-0.1823, -0.4755, -0.1059] → [0.1886, 0.4736, 0.1097] | 0.3710 × 0.9491 × 0.2156 |
| 512 Sage | 353,453 | 706,807 | False | True | 0.016462 | 0.937982 | [0.00325, -0.03835, -0.00011] | [-0.1823, -0.4755, -0.1059] → [0.1886, 0.4736, 0.1096] | 0.3710 × 0.9491 × 0.2155 |
| 1024 Sage | 1,460,060 | 2,920,887 | False | True | 0.015822 | 0.953763 | [0.00152, -0.03372, -0.00027] | [-0.1840, -0.4741, -0.1061] → [0.1872, 0.4740, 0.1060] | 0.3712 × 0.9481 × 0.2121 |
| 1536 Sage | 3,229,276 | 6,458,702 | False | True | 0.015741 | 0.938440 | [0.00166, -0.03883, -0.00082] | [-0.1845, -0.4744, -0.1074] → [0.1871, 0.4741, 0.1084] | 0.3716 × 0.9485 × 0.2158 |

Surface comparisons use 100,000 surface samples per mesh in each direction (chamfer in model units):

| Pair | Chamfer mean | Median | p95 | Max | Volume rel. diff | Area rel. diff | Extent rel. diff (x, y, z) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 512 Sage vs 512 SDPA | 0.00152 | 0.00143 | 0.00296 | 0.00717 | 0.008 % | 0.011 % | [0.001, -0.003, 0.026] % |
| 512 Sage vs 1024 Sage | 0.00247 | 0.00227 | 0.00472 | 0.01138 | 3.890 % | 1.683 % | [0.068, -0.105, -1.577] % |
| 1024 Sage vs 1536 Sage | 0.00177 | 0.00168 | 0.00325 | 0.00830 | 0.515 % | 1.607 % | [0.091, 0.039, 1.761] % |
| 512 Sage vs 1536 Sage | 0.00254 | 0.00235 | 0.00484 | 0.01229 | 4.385 % | 0.049 % | [0.158, -0.066, 0.156] % |
| Coarse (scaled ×0.47468, bbox-centred) vs 512 Sage | 0.00288 | 0.00265 | 0.00553 | 0.01419 | 6.003 % | 3.739 % | [-0.647, -0.042, 0.689] % |

Sage vs SDPA at 512 is nearly identical (chamfer mean 0.00152 on a 0.95-unit-tall mesh, 0.008 % volume difference;
the 100k-sample chamfer noise floor for area 0.94 is ~0.0015).
Stage outputs share the same coordinate frame and scale (the test coarse mesh is uniformly scaled by ~0.475 in the
Direct3D output frame); 1024/1536 refinements move the surface by ~0.002 model units on average relative to 512.
A locally rendered front preview of the 1536 8-step output (`preview_1536_s8.png`, not committed) shows the coat,
cross-body strap, satchel, belt and boots, and the coarse-aligned comparison confirms the refined surface follows
the coarse input.


### Whale multiview character sheet: new mesh set and remaining feature tests

A supplied 1280×960 character sheet (not included in this repository) has three distinct drawings: front (x 20–439),
side/left (x 495–841; the character faces the viewer's left, i.e. shows the model's left side → Direct3D `left`,
azimuth 90) and back (x 870–1264). Locally, crops were made in `whale_views/{front,left,back}.png` and foreground
RGBA masks came from ComfyUI's core BiRefNet `RemoveBackground`. Because the sheet has no top/bottom drawings, the
top (+Y) and bottom (−Y) views used for the top/bottom slots were orthographic RGBA renders of the VecShape coarse
mesh (`whale_views/top_rgba.png`, `bottom_rgba.png`) — distinct directional images, not original art.

Coarse mesh: the VecShape ComfyUI node on the front view (50 steps, 4096 latents, 512 resolution, SageAttention)
produced 897,810 vertices / 1,795,888 faces (watertight), simplified with pyfqmr to **12,000 triangles / 5,936
vertices** (`whale_coarse.glb`). Patch counts with the ROCm voxelizer: **12,676** (512), **56,769** (1024),
**135,304** (1536). All Direct3D runs used guidance 4.0, cfg, seed 0, fp16 unless noted, `accel_mode=lossless`
(effective `off`), `attention_backend=efficient` (SageAttention active), `offline=true`; steps below. Outputs are in
a local `whale_run/out/` folder, with logs in local `whale_run/` (test artifacts, not committed to this repository).

| Mesh | Setup | Sampling time / peak | Vertices / triangles | Volume | Area | Watertight / winding |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `single_512_s4_fill0` | single view, 512, fp16, 4 steps, `fill_holes=false` | 12.70 s / 2.85 GiB | 821,960 / 1,642,870 | 0.063427 | 2.098712 | False / True |
| `single_512_s4_fill1` | same, `fill_holes=true` | 12.60 s / 2.85 GiB | 821,960 / 1,643,036 | 0.063429 | 2.098993 | **True** / True |
| `mv512_facing` | front+left+back, `facing`, 4 steps | 36.33 s / 2.83 GiB | 817,019 / 1,632,969 | 0.063383 | 2.084989 | False / True |
| `mv512_visible` | front+left+back, `visible`, 4 steps | 36.37 s / 2.83 GiB | 819,111 / 1,637,248 | 0.063429 | 2.090493 | False / True |
| `mv512_blend` | front+left+back, `blend`, 4 steps | 35.55 s / 2.83 GiB | 813,890 / 1,627,051 | 0.063429 | 2.077019 | False / True |
| `mv512_average` | front+left+back, `average`, 4 steps | 36.31 s / 2.83 GiB | 811,131 / 1,621,467 | 0.063489 | 2.069770 | False / True |
| `mv512_topbottom` | front+left+back+top+bottom, `facing`, 2 steps | 26.01 s / 2.83 GiB | 779,437 / 1,558,843 | 0.063306 | 2.020975 | False / True |
| `single_1024_bf16_s4` | 1024, **bf16**, 4 steps | 65.71 s / 5.75 GiB | 3,375,458 / 6,750,180 | 0.061466 | 2.159208 | True / True |
| `single_1536_bf16_s4` | 1536, **bf16**, 4 steps | 375.64 s / 10.41 GiB | 7,790,420 / 15,572,738 | 0.061310 | 2.212451 | False / True |
| `single_1536_dual_s4` | 1536, fp16, **dual contouring**, 4 steps | 205.78 s / 7.85 GiB (DC 4.24 s / 4.59 GiB) | 7,748,656 / 15,539,926 | 0.061322 | 2.184371 | False / True |

Other phases: voxelization 0.8–0.9 s; encode_image 7.8–8.7 s (at 1536: bf16 8.72 s / 2.07 GiB, fp16 8.38 s /
2.07 GiB); final extraction 0.26–0.53 s for marching cubes at 512/1024, 1.59 s (MC) / 4.24 s (DC) at 1536.
The bf16 1536 run peaked at 10.41 GiB allocated, below the device's reported 15.98 GiB VRAM.

**What this covers:** multiview **blend / average / visible / facing** with three genuinely distinct art views;
**top and bottom** view slots with distinct rendered views; **bf16 at 1024 and 1536**; **dual contouring at 1536**;
and **fill_holes** (pure-PyTorch fallback) on the 512 whale mesh (watertight False → True, +166 triangles,
identical vertices). `fill_holes` is not exposed in the node UI; enable it in a worker job config with
`"fill_holes": true` or with the environment variable `DIRECT3D_V3_FILL_HOLES=1`. Note the top/bottom images are
derived from the coarse VecShape mesh, not independent art.

Surface comparisons (100,000 surface samples each way; mean/median/p95/max in model units):

| Pair | Mean | Median | p95 | Max | Volume diff | Area diff | Extent diff (x, y, z) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 512 fill0 vs fill1 | 0.00225 | 0.00211 | 0.00437 | 0.01193 | 0.003 % | 0.013 % | 0 % |
| 512 single vs mv facing | 0.00230 | 0.00217 | 0.00445 | 0.01206 | 0.070 % | 0.654 % | [-0.047, 0.021, 0.023] % |
| mv facing vs visible | 0.00227 | 0.00214 | 0.00439 | 0.01192 | 0.072 % | 0.264 % | [0.047, -0.012, 0.028] % |
| mv facing vs blend | 0.00233 | 0.00218 | 0.00450 | 0.01969 | 0.073 % | 0.382 % | [-0.031, 0.003, 0.003] % |
| mv facing vs average | 0.00234 | 0.00220 | 0.00448 | 0.01633 | 0.168 % | 0.730 % | [-0.079, 0.013, 0.018] % |
| mv facing vs topbottom | 0.00237 | 0.00223 | 0.00449 | 0.01494 | 0.120 % | 3.070 % | [-0.017, -0.052, 0.094] % |
| 512 fill1 vs 1024 bf16 | 0.00325 | 0.00292 | 0.00658 | 0.02097 | 3.094 % | 2.869 % | [-0.316, -0.200, -0.174] % |
| 1024 bf16 vs 1536 bf16 | 0.00246 | 0.00232 | 0.00462 | 0.01164 | 0.254 % | 2.466 % | [-0.093, 0.057, -0.116] % |
| 1536 bf16 vs 1536 dual | 0.00228 | 0.00215 | 0.00445 | 0.01026 | 0.018 % | 1.269 % | [-0.006, -0.006, -0.022] % |
| 512 fill1 vs 1536 bf16 | 0.00332 | 0.00299 | 0.00671 | 0.02065 | 3.340 % | 5.405 % | [-0.409, -0.143, -0.289] % |

Chamfer noise floor: with 100,000 samples over area ≈ 2.0–2.2, the mean nearest-sample spacing is
`0.5·sqrt(A/N)` ≈ **0.0023** model units. Values around 0.0023 (including fill0 vs fill1, which differ only by the
166 hole-filling triangles) mean the surfaces are indistinguishable at this sampling level; larger means such as
0.0032–0.0033 reflect stage-resolution differences (512 vs 1024/1536). A locally rendered contact sheet (`whale_preview_sheet.png`, not committed) was inspected: all meshes show the chibi
character with fin ears, long hair, frilled dress, shoes and whale tail; 1024/1536 visibly resolve more hair and frill
detail than 512.

## ROCm notes and limitations

- **Acceleration modes:** `lossless` / `fast` / `fastest` use NVIDIA-tuned Triton kernels and SM120/CUDA checks;
  they are disabled on ROCm and the worker logs `effective: off`. Use `off` on ROCm; the optional SageAttention path
  remains available for attention when installed (on the 512 preview it was nearly tied with AOTriton SDPA).
- **CUDA extensions not used:** `cudavoxelize.*.pyd`, `_d3patch_sm120.*.pyd` and `fillhole_cpp` are CUDA-only.
  Voxelization falls back to the PyTorch SAT implementation on ROCm; parity with the CUDA kernel's exact patch list
  was not verified. `fill_holes` is off by default; with `"fill_holes": true` / `DIRECT3D_V3_FILL_HOLES=1` the
  pure-Python loop fan fallback fills closed boundary loops (watertight on the 512 whale test; it is a simple fan,
  not the missing CUDA `fillhole_cpp`, and was not tested on dual-contouring output).
- **Stage coverage:** all three stages (512, 1024, 1536) were downloaded and executed, up to **135,304 patches** at
  1536 (bf16 and dual-contouring whale runs, 4 steps). Memory/time for a full 150k-patch mesh were not measured.
- **SDPA at 1536:** without `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, DINOv3 at image size 1536 falls back to
  the math SDPA kernel and peaked at ~16.3 GiB allocated (16,677 MiB; host spilling on the 16 GB card) in 59 s, and the stage
  later failed in the decoder's final linear. The worker now sets that variable before importing torch; with it the
  encoder takes 8.58 s at 2.07 GiB. `DIRECT3D_V3_ATTENTION=sdpa` only disables SageAttention for the VecShape
  attention calls; DINOv3 still uses the AOTriton SDPA path.
- **SageAttention specifics:** `sageattention-rocm==2.2.0.post2` native/Triton paths were validated on ROCm 7.2.1 /
  PyTorch 2.9.1 upstream; this fork tested it on ROCm 10.2 / PyTorch 2.15. It handles head_dim 96, fp16/bf16, NHD,
  unequal query/key lengths, no mask. With AOTriton SDPA enabled, SageAttention and SDPA fallback were nearly tied
  on the 512 preview (12.70 s vs 12.24 s sampling); the SDPA fallback was not timed at 1024/1536. `triton-windows`
  prints a benign `TRITON_DEFAULT_FP_FUSION` warning.
- **Tested feature paths on ROCm:** bf16 at 512/1024/1536 (works; encode slower than fp16, 1536 run peaked at
  10.41 GiB), `sharp_edges` dual contouring at 512 and 1536, `apg` and `fdg` guidance, `cfg_skip_last_steps`,
  multiview `facing` / `visible` / `blend` / `average` with distinct front+left+back views and top+bottom view slots
  (top/bottom rendered from the coarse mesh), shared-unconditional fast mode, `shrink_to_fit`, forced block
  streaming (`DIRECT3D_V3_STREAM_BLOCKS=1`), `max_tokens=150000` on 1536 runs up to 135,304 patches, and
  `fill_holes` at 512 (pure-Python fallback).
- **Not tested on ROCm:** `setup.cmd` (CUDA-only), CUDA GPU behaviour, a real 150k-patch mesh (tested up to 135,304
  patches), automatic 80k-patch block-streaming trigger (forced at 512/1 step instead), top/bottom conditioning
  from genuine top/bottom artwork (coarse-mesh renders were used), `fill_holes` at 1536 or with dual contouring, and
  a fresh end-to-end run of `setup_amd.py`.
- **Model mirror/licence:** DINOv3 weights come from `bschooled/dinov3-vith16plus-pretrain-lvd1689m` as requested;
  that repository is an ungated community mirror of Meta's gated model. The DINOv3 License governs the weights.

## Licence

Node code in this fork and upstream is MIT — see [LICENSE](./LICENSE) and
[`ComfyUI-Direct3D-V3/vendor/Direct3D-V3/LICENSE`](./ComfyUI-Direct3D-V3/vendor/Direct3D-V3/LICENSE). The DINOv3
image-encoder weights are governed by Meta's DINOv3 License; check that licence before using the model files.

---

## Upstream documentation (NVIDIA GPUs)

The following sections are the original README of
[Mstafa-awad/Direct3D-V3_Comfyui_Nodes](https://github.com/Mstafa-awad/Direct3D-V3_Comfyui_Nodes), kept for
reference. Their NVIDIA/CUDA instructions and RTX 5050 measurements were not re-run by this fork.

**Made by Mostafa Awad ([@MostAadTech](https://github.com/Mstafa-awad)) —
[github.com/Mstafa-awad/Direct3D-V3_Comfyui_Nodes](https://github.com/Mstafa-awad/Direct3D-V3_Comfyui_Nodes)**

Turns a coarse 3D mesh (from TRELLIS.2, Pixal3D, Hunyuan3D, …) into a highly detailed mesh with
[Direct3D-V3](https://huggingface.co/wushuang98/Direct3D-V3), on 8 GB GPUs.

- **One node:** plug the `MESH` from your TRELLIS.2 / Pixal3D nodes straight in. No loader or file paths needed.
- **Mesh out:** connect the output to ComfyUI's **Save 3D Model** or any mesh node, or tick `save_file` to export GLB / OBJ / PLY / STL directly.
- **Up to about 2× faster** with custom Triton INT8 / FP16 kernels.
- **Small download:** INT8 models are 5.9 GB instead of 18 GB.
- **Multiview node:** add back, side, top or bottom photos.
- **Sharp-edges mode** (dual contouring) for buildings and hard-surface models.

### Basic workflow

```
[Load Image] ──────────────┬──────────────► image
                           ▼
[TRELLIS.2 / Pixal3D] ── MESH ──► [Direct3D-V3 Refine] ── mesh ──► [Save 3D Model]
                                       (or tick save_file + pick glb / obj / ply / stl)
```

Use the **same image** for the coarse model and for Direct3D-V3. An image with a transparent background works best;
otherwise connect a `mask`.

### Install (Windows, NVIDIA GPU)

1. Download the zip that matches your setup:

   | Zip | Python | CUDA / torch | GPUs |
   |---|---|---|---|
   | `ComfyUI-Direct3D-V3-Windows-cu128_int8_v2.zip` | 3.12 | 12.8 / torch 2.8 | NVIDIA RTX, 8 GB+ (tested on RTX 5050) |
   | `ComfyUI-Direct3D-V3-Windows-cu130_int8_v2.zip` | 3.13 | 13.0 / torch 2.12 | NVIDIA RTX, 8 GB+, needs a CUDA 13 driver |

2. Unzip into `ComfyUI/custom_nodes/` so that you get `ComfyUI/custom_nodes/ComfyUI-Direct3D-V3/`.
3. Run `setup.cmd` inside that folder. It creates a private Python runtime, so ComfyUI's own packages are not touched,
   and downloads the INT8 models.
   - `setup.cmd`: only the 1536 model, plus the image encoder.
   - `setup.cmd --stage all`: all stages (512, 1024, 1536), needed for `start_from`.
   - `setup.cmd --birefnet`: also adds automatic background removal for images without alpha.
4. Restart ComfyUI and search for **Direct3D-V3 Refine**.

The models come from the INT8 Hugging Face repository. They are the original Direct3D-V3 weights stored as INT8, about
3× smaller with near-identical output. `setup.cmd --original` downloads the original full-size weights instead.

### Direct3D-V3 Refine — settings

| Setting | What it does | Default |
|---|---|---|
| `mesh` | Coarse mesh (`MESH` output of TRELLIS.2 / Pixal3D / Hunyuan3D nodes) | – |
| `image` | The image the coarse mesh was made from | – |
| `resolution` | Final detail: **1536** = most detail, **1024** = balanced, **512** = quick preview | 1536 |
| `start_from` | Run lower stages first, e.g. 1024 → 1536. *same as resolution* = one stage (usually best) | same as resolution |
| `steps` | Denoising steps. 8 is enough; more is slower and rarely better | 8 |
| `guidance` | How strongly to follow the image | 4.0 |
| `seed` | Change for a different variation | 0 |
| `speed` | **lossless** (same quality, ~1.6× faster), **fast** (~2×, tiny change), **fastest** (~2.2×), **off** (original) | lossless |
| `max_tokens` | Patch limit. About 150k fits an 8 GB GPU at 1536 | 150000 |
| `fit_large_meshes` | On: very large meshes are scaled down to fit `max_tokens`. Off: stop with an error | on |
| `sharp_edges` | Keep hard edges and corners (buildings, props, mechanical). Off = smooth surfaces (characters, organic) | off |
| `save_file` | Also save the mesh to `ComfyUI/output/Direct3D-V3/` | off |
| `file_format` | Format for `save_file`: glb, obj, ply, stl | glb |
| `filename_prefix` | File name start for `save_file` | Direct3D-V3 |

Optional inputs:

| Setting | What it does | Default |
|---|---|---|
| `mask` | Foreground mask (white = object), if the image has no transparency | – |
| `guidance_method` | **cfg** standard, **apg** slightly gentler guidance, **fdg** extra guidance on fine detail | cfg |
| `skip_guidance_last_steps` | Run the last N steps without guidance (about 6% faster each, same quality at 1) | 0 |

**Outputs:**
- `mesh`: the refined `MESH`, for Save 3D Model or any mesh node.
- `file_path`: the saved file, or empty when `save_file` is off.

### Direct3D-V3 Refine Multiview

Same settings, plus optional `back`, `left`, `right`, `top` and `bottom` images, each with an optional mask. Every
surface patch takes its detail from the view that sees it most directly. Each extra view adds about one more sampling
pass. `multiview_speed = fast` makes views share one guidance pass, about 45% less time per view with a tiny change.

Camera directions: `left` is the model's left side (camera on +x, the right side of the front image) and `right` is the
model's right side. `top` shows the front of the model at the image's bottom edge; `bottom` shows it at the top edge.

### Tips

- **Very big or complex meshes** (houses, scenes) can need more than 150k patches. `fit_large_meshes` scales them down
  automatically. Running at 1024 with the mesh scaled down often keeps more image detail than 1536 heavily scaled down.
- **Watertight coarse meshes** need fewer patches than meshes with double walls or hidden inner faces.
- **Memory:** close other GPU apps. The node unloads ComfyUI models before it runs and uses a separate worker process.

### Speed (RTX 5050 Laptop 8 GB, 1536, 152k patches, 8 steps)

| speed | Sampling time |
|---|---|
| off (original) | 925 s |
| lossless | 576 s |
| fast | 459 s |
| fastest | 425 s |

### Older workflows

The previous nodes (mesh-file loader, connected-mesh refine) are still available under **Direct3D-V3/legacy**, so old
workflows keep working.

### Credits and license

- **Node, acceleration, INT8 models, multiview, guidance options and sparse dual contouring:**
  Mostafa Awad (@MostAadTech), MIT License (see `LICENSE`).
- **Direct3D-V3 model and code:** DreamTech, MIT License (see `vendor/Direct3D-V3/LICENSE`).
- **Image encoder:** Meta DINOv3, under the DINOv3 License.
- **Optional background removal:** BiRefNet (MIT).

If you share results or build on this work, please credit **@MostAadTech**.

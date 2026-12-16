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
  backends now route to a vectorized PyTorch SAT triangle-vs-patch kernel that marks the same one-voxel-dilated patch
  set. It is conservative; exact patch-count parity with the CUDA kernel was not measured.
- **Optional SageAttention ROCm attention** (`flash_sdpa_compat.py`): when `sageattention-rocm` is installed and
  `torch.version.hip` is set, the three helpers used by Direct3D (`flash_attn_varlen_qkvpacked_func`,
  `flash_attn_qkvpacked_func`, `flash_attn_varlen_kvpacked_func`) call `sageattn(..., tensor_layout="NHD")` for
  head_dim 96 fp16/bf16; otherwise they use the existing PyTorch SDPA path. Set `DIRECT3D_V3_ATTENTION=sdpa` to force
  SDPA. If SageAttention is missing or raises, it falls back to SDPA with a log line.
- **NVIDIA-tuned acceleration disabled on ROCm** (`accel/__init__.py`): the bundled Triton/INT8 kernels and
  CUDA capability checks target SM80+/RTX; on ROCm `accel_mode` (`speed`) resolves to `off` with a log message. The
  SageAttention path in `flash_sdpa_compat.py` still accelerates attention.
- **DINOv3 encoder compatibility** (`vendor/Direct3D-V3/direct3d/models/image_encoder.py`): uses `rope_embeddings`
  on transformers 4.x and `rotary_emb` on transformers 5.x (tested with transformers 5.27.1).
- **ROCm SDPA and large-output fixes** (`worker.py`, `vendor/Direct3D-V3/direct3d/models/decoder.py`): the worker
  sets `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` before torch is imported so PyTorch uses its AOTriton
  flash/memory-efficient SDPA kernels for the DINOv3 encoder (1536 encoding: 8.58 s, 2.12 GiB peak, instead of the
  math fallback's 59.11 s and 16.7 GiB peak). `DecoderFinalLayer` runs norm + linear in 2,048-patch chunks above
  16,384 patches because a single 28M-row rocBLAS GEMM at 1536 failed with `HIPBLAS_STATUS_INTERNAL_ERROR`.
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
| Geometry weights | `MostAadTech/Direct3D-V3-INT8` `shape_transformers_512` and `shape_transformers_1536` (1.40 GB each) |
| Image encoder | `bschooled/dinov3-vith16plus-pretrain-lvd1689m` (`model.safetensors`, 3.36 GB) |

Both the 512 and 1536 stages were downloaded and executed in this fork; the 1024 stage, CUDA/NVIDIA behaviour,
multiview, `sharp_edges` dual contouring and meshes above ~55k patches were not run. The DINOv3 encoder mirror is an
unofficial copy of Meta's gated `facebook/dinov3-vith16plus-pretrain-lvd1689m`; the DINOv3 License applies — review
it before use.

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

   Do **not** run `setup.cmd` / `setup_windows.py` on AMD: they create a CUDA `.runtime` venv and download CUDA
   PyTorch. The patched node looks for `.runtime` first; if it is absent it uses ComfyUI's Python. To point it at a
   specific interpreter, set `DIRECT3D_V3_PYTHON` to its `python.exe`.

3. **Python dependencies.** The node needs `numpy<3`, `Pillow>=10`, `trimesh>=4`, `transformers`, `safetensors`,
   `scikit-image`, `pyfqmr` (used by the mesh simplifier), `timm`, `kornia`, `einops`, `psutil` and
   `huggingface_hub`. In the tested ComfyUI ROCm venv these were already installed by the VecShape setup. If a
   package is missing, install it into the same venv with `torch`/`torchvision` pinned (do not let pip replace the
   ROCm wheels); `requirements-windows.txt` lists the upstream set.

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
   python setup_amd.py --stages all     # 512 + 1024 + 1536 stages (1024 not tested here)
   ```

   The helper downloads from `MostAadTech/Direct3D-V3-INT8` (INT8 stage checkpoints, 1.40 GB each) and
   `bschooled/dinov3-vith16plus-pretrain-lvd1689m` (DINOv3 ViT-H+ encoder, 3.36 GB) into the expected layout:
   `config.json`, `model_index.json`, `shape_transformers_<stage>/{config.json,model.safetensors}` and
   `image_encoder/{config.json,model.safetensors,preprocessor_config.json}`. In the validation run the same files (stages 512 and 1536 plus the encoder)
   were fetched directly from those repositories' URLs; the helper itself was syntax-checked and `--help` checked.

6. **Restart ComfyUI** and search for **Direct3D-V3 Refine**. Feed a coarse mesh (`MESH`), the same image, and either
   an RGBA image with alpha or a foreground `mask` (white = object); with a mask the worker skips its own BiRefNet
   download. Set `resolution` to a stage you downloaded. On ROCm set speed / `accel_mode` to `off` if your workflow
   exposes the legacy node's option (all modes resolve to `off` automatically with a log line).

## Measured on RX 7800 XT (this fork)

### Stage 512 (preview)

Test input: an 8,000-triangle simplified humanoid coarse mesh (3,990 vertices) with the matching 1024×1024 RGB
reference image, `resolution=512`, `steps=8`, `guidance=4.0`, `seed=0`, `max_tokens=6000`,
`token_fit=preserve_scale`, `dtype=fp16`, `accel_mode=lossless` (effective `off` on ROCm), `attention_backend=efficient`.

| Phase | Time | Peak GPU allocation | Notes |
| --- | ---: | ---: | --- |
| Sparse patch voxelization (pure PyTorch fallback) | 0.73 s | 65 MiB | 5,378 patches from 8,000 triangles |
| Load / encode image (DINOv3 ViT-H+ streamed to GPU) | 1.34 s + 7.28 s | 1.64 / 1.84 GiB | 20 heads, 32 layers, image size 512 |
| Load INT8 stage 512 to GPU | 0.89 s | 2.66 GiB | w8g32 dequantized to FP16 on load |
| Sampling, 8 steps with CFG, SageAttention | 12.22 s | 2.68 GiB | 1.26 s/step including first-call warm-up |
| Sparse marching cubes | 0.22 s | 197 MiB | 353,394 vertices, 706,697 triangles |
| ComfyUI prompt total (BiRefNet mask + worker) | 32.87 s | — | legacy `Direct3DRefineFileClean` node, output GLB 12.7 MB |

- **SDPA fallback comparison** (same input/flags, `DIRECT3D_V3_ATTENTION=sdpa`): sampling **19.95 s** vs **12.22 s**
  with SageAttention (1.63× faster sampling), output 353,346 vertices / 706,589 triangles vs 353,394 / 706,697.
- **Modern node check:** `Direct3DV3Refine.refine` was called directly with a 4-step run: 24.9 s total, returned a
  `MESH` with 344,110 vertices / 688,143 triangles and wrote a GLB. The end-to-end ComfyUI graph test used the legacy
  `Direct3DRefineFileClean` node, which shares the same `_launch`/worker path.

### Stage 1536 (default resolution)

Same 8,000-triangle coarse mesh and reference image, `resolution=1536`, `steps=8`, `guidance=4.0`, `seed=0`,
`max_tokens=100000` (54,661 patches accepted, no shrink), `dtype=fp16`, `accel_mode=lossless` (effective `off`),
`attention_backend=efficient` (SageAttention active).

| Phase | Time | Peak GPU allocation | Notes |
| --- | ---: | ---: | --- |
| Sparse patch voxelization (pure PyTorch fallback) | 0.75 s | 157 MiB | 54,661 patches from 8,000 triangles |
| Load / encode image (DINOv3 ViT-H+ at image size 1536) | 1.32 s + 8.58 s | 1.64 / 2.12 GiB | 9,221 tokens; AOTriton SDPA enabled by the worker |
| Load INT8 stage 1536 to GPU | 0.79 s | 2.82 GiB | w8g32 dequantized to FP16 on load |
| Sampling, 8 steps with CFG, SageAttention | 145.39 s | 4.88 GiB | ~18.2 s/step average; a 1-step smoke run took 10.46 s |
| Sparse marching cubes | 0.49 s | 1.90 GiB | 3,229,276 vertices, 6,458,702 triangles |
| GLB serialization | 0.35 s | — | 116 MB GLB |

The 512 run above is a small 5,378-patch preview; the 1536 run used 54,661 patches, still below the 150k default
`max_tokens` cap. These numbers show the port works on ROCm at the stage default resolution and are not a
like-for-like comparison with the upstream RTX 5050 benchmark.

## ROCm notes and limitations

- **Acceleration modes:** `lossless` / `fast` / `fastest` use NVIDIA-tuned Triton kernels and SM120/CUDA checks;
  they are disabled on ROCm and the worker logs `effective: off`. Use `off` on ROCm; SageAttention still accelerates
  the attention calls when installed.
- **CUDA extensions not used:** `cudavoxelize.*.pyd`, `_d3patch_sm120.*.pyd` and `fillhole_cpp` are CUDA-only. The
  worker passes `fill_holes=False` to `sparse_mc_infer`, so `fillhole_cpp` is not imported; voxelization falls back
  to the PyTorch implementation on ROCm. The fallback marks patches with a one-voxel-dilated SAT test; parity with
  the CUDA kernel's exact patch list was not verified.
- **Stage coverage:** the 512 and 1536 stages were downloaded and executed; the 1024 stage was not downloaded or
  tested. The 1536 run used 54,661 patches (`max_tokens=100000`), not the 150k default cap; memory and time at 150k
  patches are unmeasured.
- **SDPA at 1536:** without `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, DINOv3 at image size 1536 falls back to
  the math SDPA kernel and peaked at ~16.7 GiB allocated (host spilling on the 16 GB card) in 59 s, and the stage
  later failed in the decoder's final linear. The worker now sets that variable before importing torch; with it the
  encoder takes 8.58 s at 2.12 GiB. `DIRECT3D_V3_ATTENTION=sdpa` only disables SageAttention for the VecShape
  attention calls; DINOv3 still uses the AOTriton SDPA path.
- **SageAttention specifics:** `sageattention-rocm==2.2.0.post2` native/Triton paths were validated on ROCm 7.2.1 /
  PyTorch 2.9.1 upstream; this fork tested it on ROCm 10.2 / PyTorch 2.15. It handles head_dim 96, fp16, NHD,
  unequal query/key lengths, no mask. `triton-windows` prints a benign `TRITON_DEFAULT_FP_FUSION` warning.
- **Untested on ROCm:** `sharp_edges` (dual contouring), multiview nodes, `cfg_skip_last_steps`, guidance `apg`/`fdg`,
  bf16, `max_tokens` at the 150k default cap, block-streaming paths, `setup.cmd`, CUDA GPU behaviour.
- **Model mirror/licence:** DINOv3 weights come from `bschooled/dinov3-vith16plus-pretrain-lvd1689m` as requested;
  that repository is an ungated community mirror of Meta's gated model. The DINOv3 License governs the weights.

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

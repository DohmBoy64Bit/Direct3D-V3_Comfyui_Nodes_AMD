"""Standalone Direct3D-V3 runner optimized for 8 GB NVIDIA GPUs.

Not imported by ComfyUI. Work is executed in a child Python 3.12 process so
ComfyUI's Python/Torch packages are untouched. No weights are bundled.
"""
import argparse
import gc
import json
import os
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "vendor" / "Direct3D-V3"
# Enable PyTorch's experimental AOTriton flash/mem-efficient SDPA kernels on ROCm before torch is imported.
# Without this, SDPA falls back to the math kernel for the DINOv3 encoder and a 1536 image peaks at ~17 GB.
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
# Embedded Pythons with a ._pth file (ComfyUI's python_embeded) do not put the script folder on sys.path.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def emit(*args):
    print(*args, flush=True)


def _phase_logger(cuda, device):
    try:
        import psutil
    except ImportError:
        psutil = None
        emit("INFO psutil unavailable; RAM metrics disabled")
    process = psutil.Process() if psutil is not None else None
    mib = 1024**2

    @contextmanager
    def phase(name, stage=None):
        cuda.synchronize(device)
        cuda.reset_peak_memory_stats(device)
        allocated_start = cuda.memory_allocated(device)
        stop = threading.Event()
        ram = {}

        def snapshot():
            memory = process.memory_info()
            available = psutil.virtual_memory().available / mib
            ram["worker_rss_peak_mib"] = max(ram.get("worker_rss_peak_mib", 0), memory.rss / mib)
            private = getattr(memory, "private", None)
            if private is not None:
                ram["worker_private_peak_mib"] = max(ram.get("worker_private_peak_mib", 0), private / mib)
            ram["system_available_min_mib"] = min(ram.get("system_available_min_mib", available), available)

        def poll():
            while not stop.wait(0.1):
                snapshot()

        monitor = None
        if process is not None:
            snapshot()
            monitor = threading.Thread(target=poll, daemon=True)
            monitor.start()
        start = time.perf_counter()
        try:
            yield
            cuda.synchronize(device)
            elapsed = time.perf_counter() - start
        finally:
            stop.set()
            if monitor is not None:
                monitor.join()
        if process is not None:
            snapshot()
        metrics = dict(phase=name, stage=stage, seconds=round(elapsed, 4),
                       gpu_allocated_start_mib=allocated_start / mib,
                       gpu_allocated_end_mib=cuda.memory_allocated(device) / mib,
                       gpu_allocated_peak_mib=cuda.max_memory_allocated(device) / mib,
                       gpu_reserved_peak_mib=cuda.max_memory_reserved(device) / mib, **ram)
        emit("PROFILE", json.dumps(metrics, separators=(",", ":")))

    return phase


def stage_list(resolution, stage_mode="cascade", start_resolution="auto"):
    """Stages to run (Made by @MostAadTech). start_resolution picks the first cascade stage; "auto" keeps the
    original behaviour (cascade = 512 upward, single_stage = target only). A start above the target runs the
    target alone."""
    target = int(resolution)
    start = str(start_resolution or "auto")
    if start == "auto":
        return [target] if stage_mode == "single_stage" else [r for r in (512, 1024, 1536) if r <= target]
    start = min(int(start), target)
    return [r for r in (512, 1024, 1536) if start <= r <= target]


def _resolve_model_location(model, *, offline, resolution, stage_mode, start_resolution="auto"):
    """Prefer this node's manual model folder over the HF cache.

    Upstream accepts either a repository ID or a real folder.  When offline=True
    and the value stays at the default repository ID, Hugging Face can only look
    in its own cache, not in models/Direct3D-V3.  Resolve explicitly here.
    """
    value = str(model or "wushuang98/Direct3D-V3").strip().strip('"').strip()
    local_root = ROOT / "models" / "Direct3D-V3"
    if value == "wushuang98/Direct3D-V3" and (local_root / "model_index.json").is_file():
        value = str(local_root)
        emit(f"INFO Using locally installed Direct3D-V3 models: {value}")

    path = Path(value).expanduser()
    if path.is_dir():
        index_path = path / "model_index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"Missing local model index: {index_path}")
        index = json.loads(index_path.read_text(encoding="utf-8-sig"))
        stages = stage_list(resolution, stage_mode, start_resolution)
        missing = []
        for stage in stages:
            folder = index.get(f"shape_transformers_{stage}")
            if not isinstance(folder, str) or not folder:
                missing.append(f"model_index.json: shape_transformers_{stage} entry")
                continue
            for file in ("config.json", "model.safetensors"):
                target = path / folder / file
                if not target.is_file():
                    missing.append(str(target))

        encoder = index.get("image_encoder")
        if isinstance(encoder, str) and encoder.startswith("./"):
            for file in ("config.json", "model.safetensors"):
                target = path / encoder / file
                if not target.is_file():
                    missing.append(str(target))

        if missing:
            raise FileNotFoundError(
                "Local Direct3D-V3 checkpoint layout is incomplete.\n"
                + "\n".join("  Missing: " + x for x in missing)
                + "\nFor a 1536-only download, set resolution=1536 and stage_mode=single_stage."
            )
        emit(f"INFO Local stage checkpoints validated: {stages}")
        return str(path.resolve())

    # If a filesystem path is explicitly provided, do not confuse it with a
    # remote repository ID: fail early with a useful explanation.
    if path.is_absolute() or value.startswith((".", "~")):
        raise FileNotFoundError(f"Direct3D-V3 model folder does not exist: {path}")
    if offline and value == "wushuang98/Direct3D-V3":
        emit("WARNING: No models/Direct3D-V3/model_index.json found next to worker.py. "
             "Offline remote-ID mode searches ONLY the HF cache.")
    return value


def _shrink_pixels(pixels, scale):
    """Scale the prepared reference image about its centre by `scale` and pad with the white border used by
    prepare_image, so it matches a coarse mesh that shrink_to_fit scaled by the same factor (Made by @MostAadTech).
    Without this, image features land up to (1 - scale) / 2 of the frame away from their geometry."""
    import torch.nn.functional as F
    size = pixels.shape[-1]
    inner = max(8, int(round(size * scale)))
    small = F.interpolate(pixels.float(), size=(inner, inner), mode="bicubic", align_corners=False,
                          antialias=True).clamp(0, 1)
    out = torch_ones_like(pixels)
    offset = (size - inner) // 2
    out[..., offset:offset + inner, offset:offset + inner] = small.to(out.dtype)
    return out


def torch_ones_like(t):
    import torch
    return torch.ones_like(t)


def _debug_save(obj, path):
    import torch
    temp = path.with_suffix(".tmp")
    with open(temp, "wb") as handle:
        torch.save(obj, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _run(config):
    options = {
        "DIRECT3D_V3_VOXEL_BACKEND": "sparse",
        "DIRECT3D_V3_TRIM_BLOCK": "1",
        "DIRECT3D_V3_HOST_SKIPS": "1",
        "DIRECT3D_V3_STAGE_QKV": "1",
        "DIRECT3D_V3_TILE_FINAL_NORM": "1",
        "DIRECT3D_V3_UNMASK_SINGLE_WINDOWS": "1",
    }
    for name, value in options.items():
        os.environ.setdefault(name, value)
    emit("INFO Clean worker options: " + ", ".join(f"{k}={os.environ[k]}" for k in options))
    if not (UPSTREAM / "direct3d" / "pipeline.py").is_file():
        raise RuntimeError("Direct3D-V3 source missing. Restore the bundled vendor folder.")
    sys.path.insert(0, str(UPSTREAM))
    import torch
    is_rocm = getattr(torch.version, "hip", None) is not None
    from flash_sdpa_compat import attention_stats, install

    attention_backend = config.get("attention_backend", "efficient")
    if attention_backend not in ("efficient", "cudnn_fp16"):
        raise ValueError(f"Unknown attention backend: {attention_backend!r}")
    use_cudnn = attention_backend == "cudnn_fp16" and config.get("dtype") != "bf16" and not is_rocm
    if attention_backend == "cudnn_fp16" and is_rocm:
        emit("INFO cudnn_fp16 is NVIDIA-only; using the efficient/PyTorch path on ROCm")
    install(cudnn_fp16=use_cudnn)
    emit(f"INFO Attention backend requested: {attention_backend}; "
         f"effective mode: {'cudnn_fp16 (experimental)' if use_cudnn else 'efficient'}"
         + (" (ROCm: SageAttention if installed, else PyTorch SDPA)" if is_rocm else ""))

    import trimesh
    from PIL import Image

    from direct3d.pipeline import Direct3DV3Pipeline
    from direct3d.schedulers import sample_x0
    from direct3d.models.image_encoder import DINOv3FeatureExtractor
    from direct3d.utils.image import prepare_image
    from direct3d.utils.mesh import export_mesh
    from coarse_input import upload_coarse
    from direct3d.utils.voxelization import mesh_patches
    from direct3d.utils.sparse_mc import sparse_mc_infer
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA/ROCm GPU is available to the Direct3D worker. Check the PyTorch GPU build and driver.")
    if tuple(map(int, torch.__version__.split("+")[0].split(".")[:2])) < (2, 8):
        raise RuntimeError("This build expects PyTorch >= 2.8 (CUDA 12.8 or ROCm).")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    backend_name = f"ROCm/HIP {torch.version.hip}" if is_rocm else f"CUDA {torch.version.cuda}"
    emit(f"INFO GPU={props.name}, VRAM={props.total_memory / 1024**3:.2f}GiB, torch={torch.__version__}, backend={backend_name}, hole_fill=disabled")
    phase = _phase_logger(torch.cuda, device)
    emit(f"INFO Accelerator allocator={torch.cuda.get_allocator_backend()}")

    dtype = torch.bfloat16 if config.get("dtype") == "bf16" else torch.float16
    import accel
    accel_mode, accel_reason = accel.check(config.get("accel_mode", "off"), device, dtype)
    emit(f"INFO Accel mode requested: {config.get('accel_mode', 'off')}; effective: {accel_mode} ({accel_reason})")
    if accel_mode != "off":
        accel.patch_runtime(accel_mode)
    debug_dir = os.environ.get("DIRECT3D_V3_DEBUG_DIR")
    if debug_dir:
        # Opt-in diagnostics: keep the exact inputs and final SDF for offline comparisons.
        import shutil
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(config["image"], debug_dir / "reference.png")
        (debug_dir / "run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        emit(f"INFO Debug dump enabled: {debug_dir}")
    model = _resolve_model_location(
        config.get("model"),
        offline=config.get("offline", False),
        resolution=config["resolution"],
        stage_mode=config.get("stage_mode", "cascade"),
        start_resolution=config.get("start_resolution", "auto"),
    )
    pipe = Direct3DV3Pipeline(
        model,
        image_encoder=None,
        torch_dtype=dtype,
        revision=None,
        local_files_only=config.get("offline", False),
        stages=(),  # IMPORTANT: do not load all 3 stage checkpoints to CPU/RAM at once.
    )
    pipe.device = device  # Do NOT call .to(): that would move all stage models at once.
    try:
        conf = pipe._read_config("config.json")
    except FileNotFoundError:
        # Upstream supports old model_index.json-only local repos.
        conf = {}
    index = pipe._read_config(conf.get("model_index", "model_index.json"))

    with phase("prepare_image"):
        img_path = Path(config["image"])
        with Image.open(img_path) as im:
            image = im.copy()
        if config.get("use_alpha", False) and image.mode == "RGBA" and image.getextrema()[3] != (255, 255):
            foreground = image
            emit("INFO Using existing input alpha mask; skipping BiRefNet")
        else:
            emit("INFO Removing background with BiRefNet (first run downloads weights)")
            try:
                foreground = pipe.remove_background(image)
            except OSError as error:
                if not config.get("offline", False):
                    raise
                raise RuntimeError(
                    "The image has no mask/alpha, so the worker needs its own BiRefNet background remover, which is "
                    "not downloaded yet and offline=true blocks the download. Fix: connect a foreground_mask (white = "
                    "object) or an RGBA image with use_alpha on, or run once with offline=false to download BiRefNet "
                    "(~900 MB).") from error
            pipe._remover = None
            torch.cuda.empty_cache()
        pixels = prepare_image(foreground)
        del image, foreground

    # Multiview node only (Made by @MostAadTech): extra reference views; empty for the single-view node.
    view_specs = config.get("views") or []
    view_pixels = []
    if view_specs:
        import multiview
        with phase("prepare_views"):
            for spec in view_specs:
                with Image.open(spec["image"]) as im:
                    view_image = im.copy()
                if (spec.get("alpha") or config.get("use_alpha", False)) and view_image.mode == "RGBA" and view_image.getextrema()[3] != (255, 255):
                    view_fg = view_image
                else:
                    emit(f"INFO Removing background of the {spec['name']} view with BiRefNet")
                    view_fg = pipe.remove_background(view_image)
                view_pixels.append(prepare_image(view_fg))
                del view_image, view_fg
            pipe._remover = None
            torch.cuda.empty_cache()
        emit("INFO Multiview views: " + ", ".join(
            f"{s['name']} (azimuth {s['azimuth']}, elevation {s['elevation']}, weight {s.get('weight', 1.0)})"
            for s in view_specs))

    with phase("load_coarse_and_upload"):
        vertices, faces = upload_coarse(config["coarse_mesh"], device)
        emit(f"INFO Coarse input: {len(vertices)} vertices, {len(faces)} triangles")
    generator = torch.Generator(device=device).manual_seed(int(config["seed"]))
    start_resolution = str(config.get("start_resolution", "auto"))
    stages = stage_list(config["resolution"], config.get("stage_mode", "cascade"), start_resolution)
    if start_resolution != "auto" and int(start_resolution) > int(config["resolution"]):
        emit(f"WARNING start_resolution {start_resolution} is above the target {config['resolution']}; "
             f"running {config['resolution']} -> {config['resolution']} instead")
    guidance_mode = str(config.get("guidance_mode", "cfg"))
    guidance_options = dict(
        guidance_mode=guidance_mode, apg_eta=float(config.get("apg_eta", 0.0)),
        apg_norm_threshold=float(config.get("apg_norm_threshold", 0.0)),
        fdg_high_scale=float(config.get("fdg_high_scale", 6.0)),
        cfg_skip_last_steps=int(config.get("cfg_skip_last_steps", 0)),
    )
    surface_extraction = str(config.get("surface_extraction", "marching_cubes"))
    emit(f"INFO Guidance={guidance_mode} " + " ".join(f"{k}={v}" for k, v in guidance_options.items()
                                                         if k != "guidance_mode")
         + f", final surface={surface_extraction}")
    max_tokens = int(config["max_tokens"])
    steps = int(config["steps"])
    cfg = float(config["guidance"])
    emit(f"INFO Stages={stages}, max_tokens={max_tokens}, steps={steps}, CFG={cfg}")
    search_margin = 8.0 if os.environ.get("DIRECT3D_V3_LEGACY_VOXEL_MARGIN") == "1" else 0.0
    emit(f"INFO Voxel search margin={search_margin:.1f}")

    encoder = None
    reuse_gelu_override = os.environ.get("DIRECT3D_V3_REUSE_GELU")
    sort_qkv_override = os.environ.get("DIRECT3D_V3_SORT_QKV")
    tile_cross_override = os.environ.get("DIRECT3D_V3_TILE_CROSS_NORM")

    def trim():
        gc.collect()
        torch.cuda.empty_cache()

    with torch.inference_mode():
        for stage in stages:
            stage_key = f"shape_transformers_{stage}"
            if stage_key not in index:
                raise RuntimeError(f"Missing stage {stage} entry in model_index.json")
            folder = index[stage_key]
            stage_config = pipe._read_config(f"{folder}/config.json")
            if stage_config["resolution"] != stage:
                raise ValueError(f"Expected the {stage} stage config in {folder}.")
            patch_size = int(stage_config["denoiser"]["patch_size"])
            emit(f"STAGE {stage} voxelize coarse mesh")
            accepted_scale = [1.0]

            def report_patches(initial, accepted, retries, scale):
                accepted_scale[0] = scale
                emit(f"INFO Stage {stage} voxelization: initial_tokens={initial}, accepted_tokens={accepted}, "
                     f"shrink_iterations={retries}, effective_mesh_scale={scale:.12g}, "
                     f"longest_axis_grid_spacings={0.95 * (stage - 1) * scale:.3f}")

            with phase("voxelization", stage):
                coords = mesh_patches(vertices, faces, stage, patch_size, max_tokens,
                                      on_accepted=report_patches, search_margin=search_margin,
                                      allow_shrink=config.get("token_fit", "preserve_scale") == "shrink_to_fit")
                if view_pixels and config.get("multiview_mode", "facing") == "facing":
                    # Multiview node only: coarse-surface normal per patch for view weighting.
                    patch_normals = multiview.patch_normals(vertices, faces, coords[:, 1:], stage, patch_size,
                                                            accepted_scale[0])
                del vertices, faces
            trim()
            emit(f"INFO Stage {stage}: {len(coords)} sparse voxel patches")
            if encoder is None:
                emit("INFO Loading configured DINOv3 image encoder")
                with phase("load_encoder_cpu", stage):
                    options = pipe._encoder_options
                    local = Path(str(options.get("model_name_or_path", ""))) / options.get("subfolder", "")
                    encoder = None
                    if (local / "model.safetensors").is_file() and os.environ.get("DIRECT3D_V3_LEGACY_DINO_LOAD") != "1":
                        try:
                            # Streams the FP32 checkpoint straight into FP16 GPU tensors (same rounding)
                            # instead of materialising 3.4 GB in CPU RAM first.
                            encoder = accel.load_dino(local, dtype, device)
                            emit("INFO DINOv3 loaded directly to GPU (streamed per tensor)")
                        except Exception as error:
                            emit(f"INFO DINOv3 streamed load unavailable ({type(error).__name__}: {error}); using transformers loader")
                            encoder = None
                            trim()
                    if encoder is None:
                        encoder = DINOv3FeatureExtractor(
                            **options, dtype=dtype, local_files_only=config.get("offline", False)
                        )
            with phase("encoder_cpu_to_cuda", stage):
                encoder.to(device)
            try:
                with phase("encode_image", stage), torch.autocast("cuda", dtype=dtype):
                    stage_pixels = pixels
                    align = os.environ.get("DIRECT3D_V3_ALIGN_SHRUNK_IMAGE", "0") == "1"  # experimental: no gain in tests
                    if align and accepted_scale[0] < 1.0:
                        # shrink_to_fit scaled the coarse mesh; scale the image identically to keep them aligned.
                        stage_pixels = _shrink_pixels(pixels, accepted_scale[0])
                        emit(f"INFO Stage {stage}: reference image scaled by {accepted_scale[0]:.4f} to stay aligned "
                             "with the shrunk mesh")
                    context = encoder(stage_pixels, int(stage_config["image_size"]))
                    if view_pixels:
                        # Keep the extra views' contexts in CPU RAM; each moves to the GPU only for its pass.
                        # Stored as FP16: the model casts the context to FP16 under autocast anyway.
                        view_contexts = [context.to("cpu", torch.float16)] + [
                            encoder(_shrink_pixels(px, accepted_scale[0]) if align and accepted_scale[0] < 1.0 else px,
                                    int(stage_config["image_size"])).to("cpu", torch.float16)
                            for px in view_pixels]
            finally:
                if stage == stages[-1]:
                    with phase("release_encoder_and_trim", stage):
                        encoder = None
                        del pixels
                        trim()
                else:
                    with phase("encoder_cuda_to_cpu_and_trim", stage):
                        encoder.cpu()
                        trim()
            if debug_dir:
                _debug_save({"coords": coords.cpu(), "context": context.cpu()}, debug_dir / f"stage{stage}_inputs.pt")
            emit(f"STAGE {stage} load checkpoint")
            stream_checkpoint = False
            if sys.platform == "win32" and isinstance(pipe.repo, Path) and stage in (512, 1024, 1536):
                if os.environ.get("DIRECT3D_V3_LEGACY_DIT_LOAD") != "1":
                    from inspect import signature
                    from safetensors import safe_open
                    stream_checkpoint = "backend" in signature(safe_open).parameters
            if stream_checkpoint:
                from direct3d.models.checkpoint import load_denoiser
                high_token_run = len(coords) > 80000 and props.total_memory <= 9 * 1024**3
                stream_blocks = os.environ.get("DIRECT3D_V3_STREAM_BLOCKS", "1" if high_token_run else "0") == "1"
                reuse_gelu = reuse_gelu_override if reuse_gelu_override is not None else ("1" if stream_blocks else "0")
                sort_qkv = sort_qkv_override if sort_qkv_override is not None else ("1" if stream_blocks else "0")
                tile_cross = tile_cross_override if tile_cross_override is not None else (
                    "1" if stream_blocks and len(coords) > 120000 else "0"
                )
                os.environ["DIRECT3D_V3_REUSE_GELU"] = reuse_gelu
                os.environ["DIRECT3D_V3_SORT_QKV"] = sort_qkv
                os.environ["DIRECT3D_V3_TILE_CROSS_NORM"] = tile_cross
                emit(f"INFO Denoiser memory mode: block_streaming={stream_blocks}, "
                     f"reuse_gelu={reuse_gelu}, sort_qkv={sort_qkv}, tile_cross_norm={tile_cross}")
                int8_stage = accel_mode in ("fast", "fastest") and stage == 1536
                with phase("load_denoiser_stream_to_cuda", stage):
                    prequantized = False
                    if int8_stage and os.environ.get("DIRECT3D_V3_INT8_FILE", "1") == "1":
                        int8_file = accel.int8_checkpoint_path(pipe._model_file(f"{folder}/config.json").parent, accel_mode)
                        if int8_file.is_file():
                            try:
                                denoiser = accel.load_int8_checkpoint(int8_file, stage_config["denoiser"], device, accel_mode)
                                prequantized = True
                                emit(f"INFO accel: loaded pre-quantized {int8_file.name}")
                            except Exception as error:
                                emit(f"INFO accel: {int8_file.name} unusable ({type(error).__name__}: {error}); "
                                     "quantizing the FP32 checkpoint instead")
                                trim()
                    if not prequantized:
                        denoiser = load_denoiser(pipe._model_file(f"{folder}/model.safetensors"),
                                                 stage_config["denoiser"], dtype, device=device,
                                                 stream_blocks=stream_blocks and not int8_stage)
                    if accel_mode != "off":
                        accel.prepare_model(denoiser, accel_mode if int8_stage else "lossless", device,
                                            stream=stream_blocks, log=emit, prequantized=prequantized)
                    if stream_blocks and not int8_stage:
                        weights = denoiser.streamed_blocks
                        emit(f"INFO Block weight streaming: {weights.host_bytes / 2**20:.1f} MiB CPU, "
                             f"{weights.staging.numel() * weights.staging.element_size() / 2**20:.1f} MiB GPU staging")
                        del weights
                    trim()
            else:
                with phase("load_denoiser_cpu", stage):
                    stage_config, denoiser = pipe._load_stage(stage, folder, None)
                with phase("denoiser_cpu_to_cuda_and_trim", stage):
                    denoiser.to(device)
                    if accel_mode != "off":
                        accel.prepare_model(denoiser, accel_mode if accel_mode in ("fast", "fastest") and stage == 1536
                                            else "lossless", device, stream=False, log=emit)
                    trim()
            sampling = stage_config["sampling"].copy()
            sampling["steps"] = steps
            sampling["guidance_scale"] = cfg
            sampling.update(guidance_options)
            if (sys.platform == "win32" and torch.__version__ == "2.8.0+cu128"
                    and torch.cuda.get_device_capability(device) == (12, 0)
                    and dtype == torch.float16 and isinstance(pipe.repo, Path) and stages == [1536]
                    and os.environ.get("DIRECT3D_V3_LEGACY_UNCOND_CROSS") != "1"
                    and denoiser.cam_decoder is None and denoiser.depth == 17
                    and all(block.attn2.to_v.bias is None and block.attn2.out_proj.bias is not None
                            for block in denoiser.blocks)):
                sampling["project_unconditional_bias"] = True

            def cb(stage_id, completed, total):
                emit(f"PROGRESS {stage_id} {completed} {total}")

            emit(f"STAGE {stage} sampling")
            try:
                if view_pixels:
                    grid = stage // patch_size
                    angles = [(0, 0)] + [(s["azimuth"], s["elevation"]) for s in view_specs]
                    frames = [multiview.ViewFrame(coords.int(), patch_size, grid, a, e) for a, e in angles]
                    priors = [float(config.get("front_weight", 1.0))] + [float(s.get("weight", 1.0)) for s in view_specs]
                    mode = config.get("multiview_mode", "facing")
                    weights = multiview.view_weights(coords[:, 1:], frames, grid, mode=mode, priors=priors,
                                                     feather=int(config.get("multiview_feather", 1)),
                                                     normals=patch_normals if mode == "facing" else None)
                    share = weights.mean(0).tolist()
                    emit(f"INFO Stage {stage} multiview patch share: " + ", ".join(
                        f"{n} {100 * w:.1f}%" for n, w in zip(["front"] + [s["name"] for s in view_specs], share)))
                    del context
                    context = view_contexts
                with phase("sample", stage), torch.autocast("cuda", dtype=dtype):
                    if view_pixels:
                        sdf = multiview.sample_views(
                            denoiser, coords.int(), view_contexts, frames, weights, generator,
                            patch_size=patch_size, resolution=stage, on_sampling_step=cb,
                            share_uncond=bool(config.get("multiview_share_uncond", False)),
                            min_share=float(config.get("multiview_min_share", 0.005)), log=emit, **sampling,
                        )
                    else:
                        sdf = sample_x0(
                            denoiser,
                            coords.int(),
                            context,
                            generator,
                            patch_size=patch_size,
                            resolution=stage,
                            on_sampling_step=cb,
                            **sampling,
                        )
            finally:
                if accel_mode != "off":
                    counts = attention_stats()
                    emit(f"INFO Stage {stage} accel attention: {counts.get('triton', 0)} Triton kernels, "
                         f"{counts['cudnn']} cuDNN, {counts['baseline']} original-path calls")
                elif use_cudnn:
                    counts = attention_stats()
                    emit(f"INFO Stage {stage} cuDNN attention: {counts['cudnn']} dispatched, "
                         f"{counts['fallback']} eligible calls fell back, "
                         f"{counts['baseline']} other calls kept the original path")
                with phase("release_denoiser_and_trim", stage):
                    del denoiser, context
                    trim()
            if debug_dir:
                _debug_save({"coords": coords.cpu(), "sdf": sdf.cpu()}, debug_dir / f"stage{stage}.pt")
            use_dc = surface_extraction == "dual_contouring" and stage == stages[-1]
            emit(f"STAGE {stage} {'dual contouring' if use_dc else 'marching cubes'}")
            with phase("dual_contouring_and_trim" if use_dc else "marching_cubes_and_trim", stage):
                if use_dc:
                    from direct3d.utils.sparse_dc import sparse_dc_infer
                    vertices, faces = sparse_dc_infer(
                        sdf.float(), coords[:, 1:], stage, patch_size,
                        threshold=float(stage_config["mc_threshold"]), log=emit,
                    )
                else:
                    fill_holes = str(config.get("fill_holes", os.environ.get("DIRECT3D_V3_FILL_HOLES", "0"))).lower() in ("1", "true", "yes")
                    vertices, faces = sparse_mc_infer(
                        sdf.float(), coords[:, 1:], stage, patch_size,
                        mc_threshold=float(stage_config["mc_threshold"]), fill_holes=fill_holes,
                    )
                del sdf, coords
                trim()
            emit(f"INFO Stage {stage} output: {len(vertices)} vertices, {len(faces)} triangles")

        emit(f"INFO Exporting raw {surface_extraction.replace('_', '-')} triangles without decimation")
        with phase("mesh_to_cpu", stages[-1]):
            out_mesh = export_mesh(vertices, faces, None)
            del vertices, faces
        raw = config.get("raw_output")
        if raw:
            # Vertices / faces for the node's MESH output (no file-format round trip).
            import numpy as np
            with phase("raw_mesh_output", stages[-1]):
                np.save(raw + ".v.npy", np.ascontiguousarray(out_mesh.vertices, dtype=np.float32))
                np.save(raw + ".f.npy", np.ascontiguousarray(out_mesh.faces, dtype=np.int32))
        if config.get("output"):
            path = Path(config["output"])
            with phase("serialize_mesh", stages[-1]):
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.suffix.lower() == ".glb":
                    out_mesh.export(str(path), include_normals=False)
                else:
                    out_mesh.export(str(path))
            emit(f"RESULT {path}")
        else:
            emit("RESULT (mesh returned to ComfyUI, no file written)")
        emit(f"INFO Completed: {len(out_mesh.vertices)} vertices, {len(out_mesh.faces)} triangles")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    try:
        with open(args.config, "r", encoding="utf-8") as handle:
            _run(json.load(handle))
    except Exception:
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()

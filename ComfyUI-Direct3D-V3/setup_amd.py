"""Download Direct3D-V3 INT8 stage checkpoints and the DINOv3 ViT-H+ image encoder for AMD/ROCm.

Usage (run with the ComfyUI Python that already has a ROCm PyTorch build):
    python setup_amd.py                 # 1536 stage only (default)
    python setup_amd.py --stages 512    # quick 512 smoke test
    python setup_amd.py --stages all    # 512, 1024 and 1536
    python setup_amd.py --models-only   # reuse for the code path; no runtime packages are installed

Files are written to models/Direct3D-V3/: config.json, model_index.json,
shape_transformers_<stage>/{config.json,model.safetensors} and
image_encoder/{config.json,model.safetensors,preprocessor_config.json}.
Nothing is installed into or replaced in the Python environment.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models" / "Direct3D-V3"
INT8_REPO = "MostAadTech/Direct3D-V3-INT8"
# Ungated mirror of facebook/dinov3-vith16plus-pretrain-lvd1689m (Meta's repo is gated; the DINOv3 License applies).
ENCODER_REPO = "bschooled/dinov3-vith16plus-pretrain-lvd1689m"
STAGES = (512, 1024, 1536)


def download(stages):
    try:
        import torch
    except Exception as error:
        raise SystemExit(f"PyTorch could not be imported: {error}")
    if getattr(torch.version, "hip", None) is None:
        print(f"WARNING: this PyTorch is not a ROCm build (torch {torch.__version__}); continuing with the model download.")
    else:
        print(f"PyTorch {torch.__version__} (HIP {torch.version.hip}), GPU available: {torch.cuda.is_available()}")
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except Exception as error:
        raise SystemExit(f"huggingface_hub is required (pip install huggingface_hub): {error}")

    MODELS.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "model_index.json"):
        hf_hub_download(INT8_REPO, name, local_dir=str(MODELS))
        print(f"OK {name}")
    for stage in stages:
        snapshot_download(INT8_REPO, local_dir=str(MODELS),
                          allow_patterns=[f"shape_transformers_{stage}/*"])
        target = MODELS / f"shape_transformers_{stage}" / "model.safetensors"
        print(f"OK shape_transformers_{stage}: {target.stat().st_size / 1e9:.2f} GB")
    enc = MODELS / "image_encoder"
    enc.mkdir(parents=True, exist_ok=True)
    snapshot_download(ENCODER_REPO, local_dir=str(enc),
                      allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"])
    target = enc / "model.safetensors"
    print(f"OK image_encoder: {target.stat().st_size / 1e9:.2f} GB")
    print("Models ready in", MODELS)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", default="1536",
                        help="comma-separated stages from 512,1024,1536, or 'all' (default: 1536)")
    parser.add_argument("--models-only", action="store_true", help="accepted for symmetry; no packages are installed")
    args = parser.parse_args()
    raw = args.stages.strip().lower()
    if raw == "all":
        stages = STAGES
    else:
        try:
            stages = tuple(int(x) for x in raw.split(",") if x.strip())
        except ValueError:
            parser.error("--stages expects 512, 1024, 1536 (comma separated) or 'all'")
        if not stages or any(s not in STAGES for s in stages):
            parser.error("each stage must be one of 512, 1024, 1536")
    download(stages)


if __name__ == "__main__":
    sys.exit(main())

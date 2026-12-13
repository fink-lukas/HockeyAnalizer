"""Model management and automatic downloading from Hugging Face (MIT-licensed weights)."""

from __future__ import annotations

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

HOCKEYRINK_REPO = "SimulaMet-HOST/HockeyRink"
HOCKEYRINK_FILENAME = "HockeyRink.pt"

HOCKEYAI_REPO = "SimulaMet-HOST/HockeyAI"
HOCKEYAI_FILENAME = "HockeyAI_model_weight.pt"


def get_device() -> str:
    """Return 'cuda:0' when an NVIDIA GPU is available, otherwise 'cpu'."""
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def ensure_models(models_dir: Path = MODELS_DIR) -> tuple[Path, Path]:
    """Download pretrained MIT-licensed HockeyRink and HockeyAI weights if missing."""
    models_dir.mkdir(parents=True, exist_ok=True)
    rink_path = models_dir / HOCKEYRINK_FILENAME
    det_path = models_dir / HOCKEYAI_FILENAME

    if not rink_path.exists():
        print(f"[models] Downloading {HOCKEYRINK_REPO}/{HOCKEYRINK_FILENAME} ...")
        hf_hub_download(
            repo_id=HOCKEYRINK_REPO,
            filename=HOCKEYRINK_FILENAME,
            local_dir=str(models_dir),
        )

    if not det_path.exists():
        print(f"[models] Downloading {HOCKEYAI_REPO}/{HOCKEYAI_FILENAME} ...")
        hf_hub_download(
            repo_id=HOCKEYAI_REPO,
            filename=HOCKEYAI_FILENAME,
            local_dir=str(models_dir),
        )

    return rink_path, det_path

"""
utils.py — Shared utilities and project-wide constants.

Central place for paths, drawing helpers, and any small
functions reused across modules.
"""

import os
from pathlib import Path

# ------------------------------------------------------------------
# Project paths  (resolved relative to the project root)
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

HAARCASCADE_PATH = PROJECT_ROOT / "haarcascades" / "haarcascade_frontalface_default.xml"
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
TRAINED_MODEL_PATH = MODELS_DIR / "face_recognizer.yml"
LABEL_MAP_PATH = MODELS_DIR / "label_map.json"

# ------------------------------------------------------------------
# Detection / recognition defaults
# ------------------------------------------------------------------
DEFAULT_SCALE_FACTOR = 1.3
DEFAULT_MIN_NEIGHBORS = 5
DEFAULT_MIN_SIZE = (50, 50)

RECOGNITION_CONFIDENCE_THRESHOLD = 70  # lower = stricter (LBPH distance)

# ------------------------------------------------------------------
# Drawing defaults
# ------------------------------------------------------------------
BOX_COLOR_KNOWN = (0, 255, 0)      # Green  — recognized face
BOX_COLOR_UNKNOWN = (0, 0, 255)    # Red    — unknown face
TEXT_COLOR = (255, 255, 255)       # White
BOX_THICKNESS = 2
FONT_SCALE = 0.8
FONT_THICKNESS = 2

# ------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------

def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it doesn't exist yet."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def project_path(*parts) -> Path:
    """Build an absolute path relative to the project root."""
    return PROJECT_ROOT.joinpath(*parts)

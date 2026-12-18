"""
trainer.py — Model training script (Phase 3).

Reads every image in dataset/<person>/, assigns a numeric label
to each person, trains an LBPH face recognizer, and saves:

    models/face_recognizer.yml   — the trained model
    models/label_map.json        — {label_id: person_name}

Usage (from project root):
    python -m src.trainer
"""

import json
import cv2
import numpy as np
from pathlib import Path

from src.utils import (
    DATASET_DIR,
    MODELS_DIR,
    TRAINED_MODEL_PATH,
    LABEL_MAP_PATH,
    ensure_dir,
)


def load_dataset(dataset_dir: Path) -> tuple:
    """
    Walk through dataset/<person>/ and return (faces, labels, label_map).

    Returns:
        faces:     list of grayscale numpy arrays.
        labels:    list of integer labels corresponding to each face.
        label_map: dict  {int_label: person_name}.
    """
    faces = []
    labels = []
    label_map = {}
    current_label = 0

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"[Trainer] Dataset directory not found: {dataset_dir}\n"
            "Run `python -m src.capture_faces --name YourName` first."
        )

    # Each sub-directory = one person
    person_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])

    if not person_dirs:
        raise ValueError(
            f"[Trainer] No person folders found inside {dataset_dir}.\n"
            "Run `python -m src.capture_faces --name YourName` first."
        )

    for person_dir in person_dirs:
        person_name = person_dir.name
        label_map[current_label] = person_name

        image_files = sorted(person_dir.glob("*.jpg"))
        if not image_files:
            print(f"  [!] Skipping '{person_name}' -- no .jpg images found.")
            continue

        print(f"  Loading {len(image_files):>4} images for '{person_name}' (label {current_label})")

        for img_path in image_files:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                labels.append(current_label)

        current_label += 1

    return faces, labels, label_map


def train_model():
    """Load the dataset, train an LBPH recognizer, and save artifacts."""
    print("\n" + "=" * 55)
    print("  Face Recognition — Model Training")
    print("=" * 55 + "\n")

    # 1. Load images -------------------------------------------------
    faces, labels, label_map = load_dataset(DATASET_DIR)

    if len(faces) == 0:
        raise ValueError("[Trainer] No face images loaded. Cannot train.")

    print(f"\n  Total images loaded: {len(faces)}")
    print(f"  People:  {list(label_map.values())}\n")

    # 2. Train LBPH recognizer ---------------------------------------
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))

    # 3. Save model + label map --------------------------------------
    ensure_dir(MODELS_DIR)
    recognizer.save(str(TRAINED_MODEL_PATH))
    print(f"  [OK] Model saved to {TRAINED_MODEL_PATH}")

    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)
    print(f"  [OK] Label map saved to {LABEL_MAP_PATH}")

    print("\n  Training complete!\n")


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------
def main():
    train_model()


if __name__ == "__main__":
    main()

"""
recognizer.py — Real-time face recognition (Phase 4).

Loads the trained LBPH model and label map, then runs the
webcam loop: detect → predict → annotate → display.

Usage (from project root):
    python -m src.recognizer
"""

import json
import cv2

from src.camera import Camera
from src.detector import FaceDetector
from src.utils import (
    TRAINED_MODEL_PATH,
    LABEL_MAP_PATH,
    RECOGNITION_CONFIDENCE_THRESHOLD,
    BOX_COLOR_KNOWN,
    BOX_COLOR_UNKNOWN,
    BOX_THICKNESS,
)


class FaceRecognizer:
    """Wraps the LBPH recognizer with label-map look-ups."""

    def __init__(self, model_path: str = None, label_map_path: str = None):
        """
        Load a previously trained LBPH model and its label map.

        Args:
            model_path:     Path to the .yml model file.
            label_map_path: Path to the JSON label map.
        """
        model_path = str(model_path or TRAINED_MODEL_PATH)
        label_map_path = str(label_map_path or LABEL_MAP_PATH)

        # --- Load recognizer ---
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer.read(model_path)
        print(f"[Recognizer] Model loaded from {model_path}")

        # --- Load label map (keys are stored as strings in JSON) ---
        with open(label_map_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.label_map = {int(k): v for k, v in raw.items()}
        print(f"[Recognizer] Label map: {self.label_map}")

    def predict(self, face_gray):
        """
        Predict the identity of a grayscale face image.

        Args:
            face_gray: Grayscale numpy array of the cropped face.

        Returns:
            (name, confidence)  where confidence is the LBPH distance
            (lower = more confident).  If the distance exceeds the
            threshold the name is returned as "Unknown".
        """
        label, confidence = self.recognizer.predict(face_gray)

        if confidence > RECOGNITION_CONFIDENCE_THRESHOLD:
            return "Unknown", confidence

        name = self.label_map.get(label, "Unknown")
        return name, confidence


def run_recognition(camera_source: int = 0):
    """Main recognition loop — detect + recognize + annotate frames."""

    detector = FaceDetector()
    recognizer = FaceRecognizer()

    print(f"\n{'='*55}")
    print("  Real-Time Face Recognition")
    print(f"  Confidence threshold: {RECOGNITION_CONFIDENCE_THRESHOLD}")
    print(f"  Press ESC to exit.")
    print(f"{'='*55}\n")

    with Camera(source=camera_source) as cam:
        while True:
            frame = cam.read_frame()
            if frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)

            faces = detector.detect_faces(frame)

            for (x, y, w, h) in faces:
                face_roi = gray[y : y + h, x : x + w]
                face_resized = cv2.resize(face_roi, (200, 200))

                name, confidence = recognizer.predict(face_resized)

                # Choose box colour
                if name == "Unknown":
                    color = BOX_COLOR_UNKNOWN
                else:
                    color = BOX_COLOR_KNOWN

                # Draw bounding box
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, BOX_THICKNESS)

                # Build label text
                conf_pct = max(0, 100 - confidence)  # invert so higher = better
                label_text = f"{name} ({conf_pct:.0f}%)"

                # Draw label with background
                detector.draw_label(frame, x, y, label_text, color)

            cv2.imshow("Face Recognition — press ESC to exit", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                print("\n[Recognition] Stopped by user (ESC).")
                break


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------
def main():
    run_recognition()


if __name__ == "__main__":
    main()

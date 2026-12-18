"""
main.py — Unified entry point for the Face Recognition project.

Provides a simple text menu to run any phase:
  1. Face Detection  (Phase 1)
  2. Capture Dataset (Phase 2)
  3. Train Model     (Phase 3)
  4. Recognize Faces (Phase 4)

Usage:
    python main.py
"""

import sys
import cv2

from src.camera import Camera
from src.detector import FaceDetector
from src.capture_faces import capture_dataset
from src.trainer import train_model
from src.recognizer import run_recognition


# ══════════════════════════════════════════════════════════════════
# Phase 1 — Real-time face detection (classic Haar Cascade demo)
# ══════════════════════════════════════════════════════════════════
def run_face_detection(camera_source: int = 0):
    """Open the webcam, detect faces, draw green rectangles."""

    detector = FaceDetector()

    print(f"\n{'='*55}")
    print("  Phase 1 — Real-Time Face Detection")
    print("  Press ESC to exit.")
    print(f"{'='*55}\n")

    with Camera(source=camera_source) as cam:
        while True:
            frame = cam.read_frame()
            if frame is None:
                continue

            faces = detector.detect_faces(frame)
            detector.draw_boxes(frame, faces)

            # Show face count on screen
            cv2.putText(
                frame,
                f"Faces: {len(faces)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )

            cv2.imshow("Face Detection — press ESC to exit", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                print("\n[Detection] Stopped by user (ESC).")
                break


# ══════════════════════════════════════════════════════════════════
# Interactive menu
# ══════════════════════════════════════════════════════════════════
def show_menu():
    """Display the main menu and return the user's choice."""
    print("\n" + "=" * 55)
    print("       AI Face Recognition System")
    print("=" * 55)
    print("  1. Face Detection     (detect + draw boxes)")
    print("  2. Capture Dataset    (collect your face images)")
    print("  3. Train Model        (train the recognizer)")
    print("  4. Recognize Faces    (real-time identification)")
    print("  0. Exit")
    print("=" * 55)
    return input("  Select an option [0-4]: ").strip()


def main():
    while True:
        choice = show_menu()

        if choice == "1":
            run_face_detection()

        elif choice == "2":
            name = input("  Enter your name: ").strip()
            if not name:
                print("  [!] Name cannot be empty.")
                continue
            try:
                count = int(input("  How many images to capture? [400]: ").strip() or "400")
            except ValueError:
                count = 400
            capture_dataset(person_name=name, max_images=count)

        elif choice == "3":
            train_model()

        elif choice == "4":
            run_recognition()

        elif choice == "0":
            print("\n  Goodbye!\n")
            sys.exit(0)

        else:
            print("  [!] Invalid option. Please choose 0-4.")


if __name__ == "__main__":
    main()

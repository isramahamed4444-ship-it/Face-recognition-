"""
capture_faces.py — Dataset collection script (Phase 2).

Opens the webcam, detects faces in each frame, crops them,
and saves the cropped grayscale images into:

    dataset/<person_name>/img_0001.jpg  …  img_NNNN.jpg

Usage (from project root):
    python -m src.capture_faces --name MyName --count 400

Tips for a good dataset:
  • Move your head slowly left / right / up / down
  • Vary your facial expressions (smile, neutral, surprised …)
  • Change distance from the camera
  • Try different lighting if possible
"""

import argparse
import cv2

from src.camera import Camera
from src.detector import FaceDetector
from src.utils import DATASET_DIR, ensure_dir


def capture_dataset(
    person_name: str,
    max_images: int = 400,
    camera_source: int = 0,
    save_size: tuple = (200, 200),
    frame_skip: int = 3,
):
    """
    Capture cropped face images for one person.

    Args:
        person_name:   Sub-folder name inside dataset/.
        max_images:    How many images to collect.
        camera_source: Webcam device index.
        save_size:     (width, height) to resize cropped faces before saving.
        frame_skip:    Save every Nth detected face for more variety.
    """
    save_dir = ensure_dir(DATASET_DIR / person_name)
    detector = FaceDetector()
    count = 0
    detect_count = 0  # total detections (including skips)

    print(f"\n{'='*55}")
    print(f"  Face Capture — collecting {max_images} images for '{person_name}'")
    print(f"  Save directory: {save_dir}")
    print(f"  Saving every {frame_skip} frames for variety.")
    print(f"  TIP: Move your head, change expressions & distance!")
    print(f"  Press ESC to stop early.")
    print(f"{'='*55}\n")

    with Camera(source=camera_source) as cam:
        while count < max_images:
            frame = cam.read_frame()
            if frame is None:
                print("[Capture] Failed to read frame — skipping.")
                continue

            faces = detector.detect_faces(frame)

            # Draw all detected faces
            display = frame.copy()
            detector.draw_boxes(display, faces)

            # Save only the *first* (largest) detected face
            if faces:
                detect_count += 1

                # Skip frames for more variety in the dataset
                if detect_count % frame_skip == 0:
                    # Sort by area descending so we pick the dominant face
                    faces_sorted = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
                    x, y, w, h = faces_sorted[0]

                    # Crop and convert to grayscale
                    face_crop = frame[y : y + h, x : x + w]
                    face_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                    face_resized = cv2.resize(face_gray, save_size)

                    count += 1
                    filename = save_dir / f"img_{count:04d}.jpg"
                    cv2.imwrite(str(filename), face_resized)

            # --- HUD overlay ---
            progress = f"Captured: {count}/{max_images}"
            cv2.putText(
                display, progress, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
            )
            # Show a green "SAVING" flash when an image is captured
            if faces and detect_count % frame_skip == 0:
                cv2.putText(
                    display, "SAVING", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )

            cv2.imshow("Face Capture — press ESC to stop", display)

            # ESC key (27) to quit early
            if cv2.waitKey(1) & 0xFF == 27:
                print("\n[Capture] Stopped by user (ESC).")
                break

    print(f"\n[Capture] Done — saved {count} images to {save_dir}\n")


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Capture face images to build a training dataset."
    )
    parser.add_argument(
        "--name", type=str, required=True,
        help="Name of the person (used as sub-folder name)."
    )
    parser.add_argument(
        "--count", type=int, default=400,
        help="Number of face images to capture (default 400)."
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Camera device index (default 0)."
    )
    args = parser.parse_args()
    capture_dataset(person_name=args.name, max_images=args.count, camera_source=args.camera)


if __name__ == "__main__":
    main()

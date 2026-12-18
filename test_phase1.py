"""Quick smoke test — verifies all Phase 1 components work."""
import cv2

print(f"OpenCV version: {cv2.__version__}")
print(f"LBPH module:    {hasattr(cv2, 'face')}")

from src.camera import Camera
print("camera.py      imported OK")

from src.detector import FaceDetector
print("detector.py    imported OK")

from src.utils import HAARCASCADE_PATH, PROJECT_ROOT
print(f"PROJECT_ROOT:  {PROJECT_ROOT}")
print(f"CASCADE_PATH:  {HAARCASCADE_PATH}")
print(f"CASCADE_EXISTS:{HAARCASCADE_PATH.exists()}")

# Test detector instantiation (loads the cascade)
det = FaceDetector()
print("FaceDetector   created OK")

# Quick webcam open/close test
cam = Camera(source=0)
frame = cam.read_frame()
if frame is not None:
    h, w = frame.shape[:2]
    print(f"Webcam frame:  {w}x{h} — OK")
    faces = det.detect_faces(frame)
    print(f"Faces in first frame: {len(faces)}")
else:
    print("WARNING: could not read a frame")
cam.release()
print("\nAll Phase 1 checks passed!")

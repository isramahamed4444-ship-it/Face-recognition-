"""
camera.py — Webcam management module.

Provides a reusable Camera class that wraps cv2.VideoCapture
with graceful error handling, automatic resource cleanup, and
configurable resolution.  Designed to be shared across every
phase of the project (detection, capture, recognition).
"""

import cv2


class Camera:
    """Manages a single webcam connection."""

    def __init__(self, source: int = 0, width: int = 640, height: int = 480):
        """
        Open the webcam.

        Args:
            source: Camera device index (0 = default webcam).
            width:  Desired frame width in pixels.
            height: Desired frame height in pixels.
        """
        self.source = source
        self.cap = cv2.VideoCapture(source)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"[Camera] Could not open webcam (index {source}). "
                "Make sure it is connected and not used by another program."
            )

        # Request the desired resolution (the driver may adjust).
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        # Read back the actual resolution the driver accepted.
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"[Camera] Opened webcam {source} at {self.width}x{self.height}")

    # ------------------------------------------------------------------
    # Core read
    # ------------------------------------------------------------------
    def read_frame(self):
        """
        Read a single frame from the webcam.

        Returns:
            frame (numpy.ndarray | None): The BGR frame, or None on failure.
        """
        ok, frame = self.cap.read()
        if not ok:
            return None
        return frame

    # ------------------------------------------------------------------
    # Context-manager support  (with Camera() as cam: ...)
    # ------------------------------------------------------------------
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def release(self):
        """Release the webcam and destroy all OpenCV windows."""
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
            print("[Camera] Webcam released.")
        cv2.destroyAllWindows()

    def is_opened(self) -> bool:
        """Return True if the webcam is still open."""
        return self.cap is not None and self.cap.isOpened()

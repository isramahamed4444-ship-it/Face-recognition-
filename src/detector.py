"""
detector.py — Face detection using Haar Cascade.

Wraps the OpenCV CascadeClassifier so every other module
(capture, recognizer, future expansions) shares a single,
tested detection pipeline.
"""

import cv2
import numpy as np

from src.utils import (
    HAARCASCADE_PATH,
    DEFAULT_SCALE_FACTOR,
    DEFAULT_MIN_NEIGHBORS,
    DEFAULT_MIN_SIZE,
    BOX_COLOR_KNOWN,
    BOX_THICKNESS,
    FONT_SCALE,
    FONT_THICKNESS,
    TEXT_COLOR,
)


class FaceDetector:
    """Haar-cascade frontal-face detector."""

    def __init__(
        self,
        cascade_path: str | None = None,
        scale_factor: float = DEFAULT_SCALE_FACTOR,
        min_neighbors: int = DEFAULT_MIN_NEIGHBORS,
        min_size: tuple = DEFAULT_MIN_SIZE,
    ):
        """
        Load the Haar cascade XML.

        Args:
            cascade_path:  Path to the XML file (defaults to project copy).
            scale_factor:  Parameter for detectMultiScale.
            min_neighbors: Parameter for detectMultiScale.
            min_size:      Minimum face size in pixels (w, h).
        """
        path = str(cascade_path or HAARCASCADE_PATH)
        self.classifier = cv2.CascadeClassifier(path)

        if self.classifier.empty():
            raise FileNotFoundError(
                f"[FaceDetector] Could not load cascade from '{path}'. "
                "Make sure the XML file exists."
            )

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

        print(f"[FaceDetector] Loaded cascade from {path}")

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------
    def detect_faces(self, frame: np.ndarray) -> list:
        """
        Detect faces in a BGR frame.

        Args:
            frame: Input image (BGR).

        Returns:
            List of (x, y, w, h) bounding boxes.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # improve contrast

        faces = self.classifier.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )

        # detectMultiScale may return an empty tuple or ndarray
        if len(faces) == 0:
            return []

        return faces.tolist()

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------
    @staticmethod
    def draw_boxes(
        frame: np.ndarray,
        faces: list,
        color: tuple = BOX_COLOR_KNOWN,
        thickness: int = BOX_THICKNESS,
    ) -> np.ndarray:
        """Draw rectangles around every detected face."""
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
        return frame

    @staticmethod
    def draw_label(
        frame: np.ndarray,
        x: int,
        y: int,
        label: str,
        color: tuple = BOX_COLOR_KNOWN,
    ) -> np.ndarray:
        """Draw a text label above a bounding box."""
        # Background rectangle for readability
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS
        )
        cv2.rectangle(
            frame,
            (x, y - th - baseline - 8),
            (x + tw + 4, y),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            frame,
            label,
            (x + 2, y - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            TEXT_COLOR,
            FONT_THICKNESS,
        )
        return frame

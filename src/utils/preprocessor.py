"""
═══════════════════════════════════════════════════════════════════════════
  PREPROCESSOR — Frame-level utilities for the detection pipeline
  ────────────────────────────────────────────────────────────────
  Handles:
    • Loading individual images (FireNet) and video frames (Bilkent)
    • Resizing, denoising, colour-space conversions
    • Iterating over dataset directories with automatic format detection
═══════════════════════════════════════════════════════════════════════════
"""

import os
import glob
import cv2
import numpy as np
from typing import Iterator, Tuple, Optional, List


# ── Supported file extensions ───────────────────────────────────────────
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
VIDEO_EXTS = {".avi", ".mp4", ".mkv", ".mov", ".wmv", ".mpg", ".mpeg"}


class FramePreprocessor:
    """
    Utility class for loading and preprocessing frames from either
    image directories (FireNet) or video files (Bilkent VisiFire).

    Parameters
    ----------
    target_size : tuple[int, int] or None
        (width, height) to resize every frame to.  None = keep original.
    denoise : bool
        Apply a fast bilateral filter to reduce sensor noise before
        colour-space conversion.  Slightly improves HSV mask quality.
    """

    def __init__(
        self,
        target_size: Optional[Tuple[int, int]] = None,
        denoise: bool = True,
    ):
        self.target_size = target_size
        self.denoise = denoise

    # ── single-frame helpers ────────────────────────────────────────────

    def load_image(self, path: str) -> Optional[np.ndarray]:
        """Read a single image from disk and preprocess it."""
        img = cv2.imread(path)
        if img is None:
            return None
        return self._preprocess(img)

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Apply preprocessing to an already-loaded BGR frame."""
        return self._preprocess(frame)

    def to_gray(self, frame: np.ndarray) -> np.ndarray:
        """Convert BGR → grayscale, with Gaussian blur for flow stability."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def to_hsv(self, frame: np.ndarray) -> np.ndarray:
        """Convert BGR → HSV for chromatic filtering."""
        return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # ── iterators over datasets ─────────────────────────────────────────

    def iter_images(self, directory: str) -> Iterator[Tuple[str, np.ndarray]]:
        """
        Yield (filepath, preprocessed_bgr_frame) for every image in a
        directory tree.  Searches recursively so nested FireNet layouts
        (fire/ , nofire/) are handled automatically.
        """
        paths = self._collect_files(directory, IMAGE_EXTS)
        for p in paths:
            img = self.load_image(p)
            if img is not None:
                yield p, img

    def iter_video_frames(
        self, video_path: str
    ) -> Iterator[Tuple[int, np.ndarray]]:
        """
        Yield (frame_index, preprocessed_bgr_frame) for every frame
        in a video file.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"  [ERROR] Cannot open video: {video_path}")
            return

        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            yield idx, self._preprocess(frame)
            idx += 1

        cap.release()

    def iter_videos(self, directory: str) -> Iterator[str]:
        """Yield the path of every video file found under *directory*."""
        return iter(self._collect_files(directory, VIDEO_EXTS))

    def get_video_info(self, video_path: str) -> dict:
        """
        Return basic metadata about a video file.

        Returns
        -------
        dict with keys: width, height, fps, total_frames
        """
        cap = cv2.VideoCapture(video_path)
        info = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
        cap.release()
        return info

    # ── private helpers ─────────────────────────────────────────────────

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Resize + optional bilateral denoising."""
        if self.target_size is not None:
            frame = cv2.resize(
                frame, self.target_size, interpolation=cv2.INTER_AREA
            )
        if self.denoise:
            # Fast bilateral filter: preserves edges while smoothing noise.
            # d=5 neighbourhood, sigmaColor=50, sigmaSpace=50
            frame = cv2.bilateralFilter(frame, 5, 50, 50)
        return frame

    @staticmethod
    def _collect_files(directory: str, extensions: set) -> List[str]:
        """Recursively find files matching any extension in the set."""
        if not os.path.isdir(directory):
            print(f"  [WARNING] Directory not found: {directory}")
            return []

        found: List[str] = []
        for ext in extensions:
            found.extend(
                glob.glob(os.path.join(directory, "**", f"*{ext}"), recursive=True)
            )
            found.extend(
                glob.glob(
                    os.path.join(directory, "**", f"*{ext.upper()}"), recursive=True
                )
            )
        return sorted(set(found))

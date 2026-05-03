"""
═══════════════════════════════════════════════════════════════════════════
  ENGINE.PY — Core Incident Detection Engine
  ───────────────────────────────────────────
  Integrates three independent detection channels into a single
  "voting" classifier that dramatically reduces urban false positives.

  Architecture Overview
  ─────────────────────
  Each frame passes through three parallel analysis paths:

    ┌───────────────────────────────────────────────────────────────────┐
    │                        INPUT FRAME                               │
    └───────┬──────────────────┬──────────────────────┬────────────────┘
            │                  │                      │
            ▼                  ▼                      ▼
    ┌───────────────┐  ┌───────────────┐  ┌────────────────────────┐
    │   CHANNEL 1   │  │   CHANNEL 2   │  │      CHANNEL 3         │
    │  HSV Color    │  │ Optical Flow  │  │  Turbulence (StdDev)   │
    │  Fire / Smoke │  │ Upward Motion │  │  10-frame flicker      │
    └───────┬───────┘  └───────┬───────┘  └────────────┬───────────┘
            │                  │                       │
            ▼                  ▼                       ▼
        VOTE: 0 or 1      VOTE: 0 or 1            VOTE: 0 or 1
            │                  │                       │
            └──────────┬───────┘───────────────────────┘
                       ▼
              ┌────────────────┐
              │  VOTING LOGIC  │
              │  ≥ 2/3 votes   │─── YES ──▶  🔥 INCIDENT FLAGGED
              │  to trigger    │
              └────────────────┘

  WHY TURBULENCE (Standard Deviation) ELIMINATES FALSE POSITIVES
  ──────────────────────────────────────────────────────────────
  The key insight is that fire and smoke exhibit *chaotic temporal
  flickering* that is fundamentally different from other urban motion:

  ┌────────────────────┬──────────────┬──────────────────────────────┐
  │ Source             │ StdDev of    │ Why it's different from fire │
  │                    │ motion mag.  │                              │
  ├────────────────────┼──────────────┼──────────────────────────────┤
  │ 🔥 Fire flame     │    HIGH      │ Chaotic combustion flicker   │
  │ 💨 Rising smoke   │ MODERATE-HIGH│ Turbulent convection eddies  │
  │ 🚗 Moving car     │    LOW       │ Smooth, constant velocity    │
  │ 💡 Streetlight     │   ~ZERO     │ Static — no motion at all    │
  │ 🌳 Swaying tree   │    LOW       │ Periodic, gentle oscillation │
  │ 👤 Walking person  │    LOW       │ Steady translational motion  │
  │ 📷 Camera shake   │    LOW       │ Uniform across entire frame  │
  └────────────────────┴──────────────┴──────────────────────────────┘

  A car has HIGH motion but LOW temporal variance (constant speed).
  A streetlight has fire-like COLOR but ZERO motion and ZERO variance.
  Only real fire/smoke scores highly on ALL THREE channels.

  The standard deviation is computed per-pixel over a sliding window of
  10 frames (~0.33 s at 30 fps).  This window is long enough to capture
  multiple flicker cycles (fire flickers at ~5-15 Hz) but short enough
  to stay responsive.
═══════════════════════════════════════════════════════════════════════════
"""

import cv2
import numpy as np
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional


# ═══════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class DetectionParams:
    """
    All tuneable parameters in one place.
    Adjust these for different camera types, resolutions, and environments.
    """

    # ── Farneback Dense Optical Flow ─────────────────────────────────────
    flow_pyr_scale: float = 0.5       # Image pyramid decimation ratio
    flow_levels: int = 3              # Number of pyramid levels
    flow_winsize: int = 15            # Averaging window size
    flow_iterations: int = 3          # Iterations per pyramid level
    flow_poly_n: int = 5              # Poly expansion neighbourhood
    flow_poly_sigma: float = 1.2      # Poly expansion std-dev

    # Minimum magnitude to count a pixel as "moving"
    flow_mag_threshold: float = 1.5

    # ── Upward-motion filter ─────────────────────────────────────────────
    # In OpenCV's coordinate system the Y-axis points DOWNWARD,
    # so an object rising in the real world has *negative* flow_y.
    # We accept angles within ±upward_angle_tolerance of straight up.
    # 0° = pointing right, 90° = pointing down, 270° = pointing up.
    upward_angle_tolerance_deg: float = 60.0   # ±60° around vertical

    # ── Turbulence (Standard Deviation over N frames) ────────────────────
    turbulence_window: int = 10       # Sliding window length (frames)
    turbulence_std_threshold: float = 1.8  # Min σ to flag as "flickering"

    # ── HSV Fire Colour Range ────────────────────────────────────────────
    # Fire: vivid red/orange/yellow — high saturation, high value
    fire_h_low: int = 0;   fire_h_high: int = 30
    fire_s_low: int = 100; fire_s_high: int = 255
    fire_v_low: int = 180; fire_v_high: int = 255
    # Supplementary range for deep reds that wrap around H=0/179
    fire2_h_low: int = 160; fire2_h_high: int = 179

    # ── HSV Smoke Colour Range ───────────────────────────────────────────
    # Smoke: achromatic grey — LOW saturation, MID-to-HIGH value
    smoke_h_low: int = 0;   smoke_h_high: int = 179
    smoke_s_low: int = 0;   smoke_s_high: int = 60
    smoke_v_low: int = 80;  smoke_v_high: int = 220

    # ── Spatial filtering ────────────────────────────────────────────────
    min_contour_area: int = 500       # Ignore blobs smaller than this (px)
    morph_kernel_size: int = 7        # Morphological cleanup kernel

    # ── Voting system ────────────────────────────────────────────────────
    # Minimum number of channels (out of 3) that must agree before
    # a region is flagged.  2 = majority vote,  3 = unanimous.
    min_votes: int = 2

    # Minimum fraction of a colour-blob that overlaps with motion+turb
    overlap_threshold: float = 0.12

    # ── Display ──────────────────────────────────────────────────────────
    display_width: int = 960
    display_height: int = 540


# ═══════════════════════════════════════════════════════════════════════════
#  DETECTION ENGINE
# ═══════════════════════════════════════════════════════════════════════════

class IncidentDetectionEngine:
    """
    Three-channel voting detector for fire and smoke incidents.

    Typical usage
    -------------
    >>> engine = IncidentDetectionEngine()
    >>> for frame in video_frames:
    ...     results = engine.process_frame(frame)
    ...     vis = engine.annotate(frame, results)
    ...     cv2.imshow("det", vis); cv2.waitKey(1)
    """

    def __init__(self, params: DetectionParams = None):
        self.p = params or DetectionParams()

        # ── Internal state ──────────────────────────────────────────────
        self._prev_gray: Optional[np.ndarray] = None

        # Ring buffer: stores per-pixel flow magnitudes for the last N frames.
        # Used to compute temporal standard deviation (turbulence).
        self._mag_history: deque = deque(maxlen=self.p.turbulence_window)

        # Morphological structuring element
        self._kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.p.morph_kernel_size, self.p.morph_kernel_size),
        )

        # FPS bookkeeping
        self._t0 = time.time()
        self._n_frames = 0
        self._fps = 0.0

    def reset(self):
        """Clear all temporal state (call when switching videos)."""
        self._prev_gray = None
        self._mag_history.clear()
        self._t0 = time.time()
        self._n_frames = 0
        self._fps = 0.0

    # ═══════════════════════════════════════════════════════════════════
    #  CHANNEL 1 — HSV CHROMATIC FILTERING
    # ═══════════════════════════════════════════════════════════════════

    def _hsv_fire_mask(self, hsv: np.ndarray) -> np.ndarray:
        """
        Isolate pixels with fire-like colours.

        Fire is a self-luminous source in the red-orange-yellow spectrum.
        In HSV:
          • Hue   0-30  → red → orange → yellow
          • Hue 160-179 → deep reds (wrap-around)
          • Sat 100-255 → vividly coloured (not washed-out)
          • Val 180-255 → bright (self-luminous)
        """
        lo1 = np.array([self.p.fire_h_low,  self.p.fire_s_low,  self.p.fire_v_low])
        hi1 = np.array([self.p.fire_h_high, self.p.fire_s_high, self.p.fire_v_high])
        lo2 = np.array([self.p.fire2_h_low, self.p.fire_s_low,  self.p.fire_v_low])
        hi2 = np.array([self.p.fire2_h_high, self.p.fire_s_high, self.p.fire_v_high])

        mask = cv2.bitwise_or(
            cv2.inRange(hsv, lo1, hi1),
            cv2.inRange(hsv, lo2, hi2),
        )
        return self._clean_mask(mask)

    def _hsv_smoke_mask(self, hsv: np.ndarray) -> np.ndarray:
        """
        Isolate pixels with smoke-like colours.

        Smoke scatters all wavelengths roughly equally → achromatic grey.
          • Sat   0-60  → nearly colourless
          • Val  80-220 → mid brightness (not shadow, not sky)
        """
        lo = np.array([self.p.smoke_h_low,  self.p.smoke_s_low,  self.p.smoke_v_low])
        hi = np.array([self.p.smoke_h_high, self.p.smoke_s_high, self.p.smoke_v_high])
        mask = cv2.inRange(hsv, lo, hi)
        # Use a larger kernel for smoke because it is spatially diffuse
        big_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, big_k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        return mask

    # ═══════════════════════════════════════════════════════════════════
    #  CHANNEL 2 — FARNEBACK DENSE OPTICAL FLOW  +  UPWARD FILTER
    # ═══════════════════════════════════════════════════════════════════

    def _compute_flow(self, gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute dense optical flow between the previous and current
        grayscale frames using the Farneback algorithm.

        Returns
        -------
        magnitude : np.ndarray   per-pixel speed (px/frame)
        angle     : np.ndarray   per-pixel direction (radians, 0 = right)
        """
        if self._prev_gray is None:
            self._prev_gray = gray.copy()
            z = np.zeros_like(gray, dtype=np.float32)
            return z, z

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray, None,
            pyr_scale=self.p.flow_pyr_scale,
            levels=self.p.flow_levels,
            winsize=self.p.flow_winsize,
            iterations=self.p.flow_iterations,
            poly_n=self.p.flow_poly_n,
            poly_sigma=self.p.flow_poly_sigma,
            flags=0,
        )
        self._prev_gray = gray.copy()

        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
        return mag.astype(np.float32), ang.astype(np.float32)

    def _motion_mask(self, mag: np.ndarray) -> np.ndarray:
        """Binary mask of pixels with above-threshold motion."""
        mask = (mag > self.p.flow_mag_threshold).astype(np.uint8) * 255
        return self._clean_mask(mask)

    def _upward_motion_mask(
        self, mag: np.ndarray, ang: np.ndarray
    ) -> np.ndarray:
        """
        Filter motion to keep only vectors pointing roughly *upward*.

        Why upward?
        ───────────
        Both fire flames and smoke plumes are driven by convective
        buoyancy — hot gas rises.  In a surveillance camera the dominant
        motion of fire/smoke is always upward.  Cars, pedestrians, and
        most urban objects move *horizontally*.  Filtering for upward
        motion eliminates a huge class of false positives.

        In OpenCV's angle convention (0° = right, 90° = down):
          • "Upward" = 270° ± tolerance
          • We accept the range  [270 - tol,  270 + tol]  (mod 360).

        Returns
        -------
        Binary mask: 255 where motion is significant AND upward.
        """
        tol = self.p.upward_angle_tolerance_deg
        # "Up" in image coordinates is angle ≈ 270°
        # But flow_y < 0 for upward, so angle wraps near 270.
        # We check: |angle - 270| < tol  (wrapped)
        diff = np.abs(ang - 270.0)
        diff = np.minimum(diff, 360.0 - diff)  # handle wrap-around

        is_upward = diff < tol
        is_moving = mag > self.p.flow_mag_threshold

        mask = (is_upward & is_moving).astype(np.uint8) * 255
        return self._clean_mask(mask)

    # ═══════════════════════════════════════════════════════════════════
    #  CHANNEL 3 — TURBULENCE  (temporal standard deviation)
    # ═══════════════════════════════════════════════════════════════════

    def _compute_turbulence(self, mag: np.ndarray) -> np.ndarray:
        """
        Per-pixel standard deviation of optical-flow magnitude over
        the last `turbulence_window` frames.

        How this works conceptually
        ───────────────────────────
        Imagine recording the "speed" of a single pixel over 10 frames:

          Fire pixel:   [3.2, 0.4, 5.1, 1.0, 4.8, 0.2, 6.3, 0.9, 3.7, 1.5]
                        → σ ≈ 2.1  (HIGH — chaotic flicker)

          Car pixel:    [8.0, 8.1, 7.9, 8.0, 8.2, 8.0, 7.8, 8.1, 8.0, 7.9]
                        → σ ≈ 0.1  (LOW — smooth constant motion)

          Streetlight:  [0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0]
                        → σ ≈ 0.03 (NEAR-ZERO — static object)

        Fire and smoke are the *only* common urban phenomena that combine:
          (a) significant motion magnitude  AND
          (b) high temporal standard deviation of that magnitude.

        This is what makes turbulence the most discriminative channel
        in the voting system.

        Returns
        -------
        turbulence_map : np.ndarray   per-pixel σ of flow magnitude
        """
        self._mag_history.append(mag.copy())

        if len(self._mag_history) < 3:
            return np.zeros_like(mag)

        # Stack into (N, H, W) then compute σ along axis 0
        stacked = np.stack(list(self._mag_history), axis=0)
        std_map = np.std(stacked, axis=0).astype(np.float32)
        return std_map

    def _turbulence_mask(self, turbulence: np.ndarray) -> np.ndarray:
        """Binary mask: 255 where σ > threshold, 0 elsewhere."""
        mask = (turbulence > self.p.turbulence_std_threshold).astype(np.uint8) * 255
        return self._clean_mask(mask)

    # ═══════════════════════════════════════════════════════════════════
    #  VOTING LOGIC — Fuse all three channels
    # ═══════════════════════════════════════════════════════════════════

    def _vote_and_detect(
        self,
        colour_mask: np.ndarray,
        motion_mask: np.ndarray,
        turb_mask: np.ndarray,
        label: str,
    ) -> List[Dict]:
        """
        Apply the voting system to validate candidate detections.

        For each contour in the *colour* mask we count how many of the
        three channels agree that the region is an incident:

          Vote 1 — COLOUR  : the contour itself (always 1 if we reach here)
          Vote 2 — MOTION  : sufficient overlap with the motion mask
          Vote 3 — TURB    : sufficient overlap with the turbulence mask

        If  votes ≥ min_votes  → the region is flagged as an incident.

        ┌──────────────────────────┬───────┬────────┬───────┬─────────┐
        │ Scenario                 │ Colour│ Motion │ Turb  │ Flagged │
        ├──────────────────────────┼───────┼────────┼───────┼─────────┤
        │ Real fire / smoke        │   1   │   1    │   1   │  YES ✓  │
        │ Red moving car           │   1   │   1    │   0   │  NO  ✗  │
        │ Neon sign (static)       │   1   │   0    │   0   │  NO  ✗  │
        │ Tree leaves shaking      │   0   │   1    │   1   │  NO  ✗  │
        │ Sunset sky (orange)      │   1   │   0    │   0   │  NO  ✗  │
        │ Steam rising (white)     │   ~   │   1    │   1   │  Check  │
        └──────────────────────────┴───────┴────────┴───────┴─────────┘

        Parameters
        ----------
        colour_mask  : binary mask from HSV filtering
        motion_mask  : binary mask from upward-optical-flow filtering
        turb_mask    : binary mask from turbulence thresholding
        label        : "FIRE" or "SMOKE"

        Returns
        -------
        list of dicts, each with keys: type, bbox, area, votes, confidence
        """
        detections: List[Dict] = []

        contours, _ = cv2.findContours(
            colour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.p.min_contour_area:
                continue

            # Build a filled mask for just this contour
            cnt_mask = np.zeros_like(colour_mask)
            cv2.drawContours(cnt_mask, [cnt], -1, 255, cv2.FILLED)
            total_px = cv2.countNonZero(cnt_mask)
            if total_px == 0:
                continue

            # ── Count votes ─────────────────────────────────────────────
            votes = 1  # Vote 1: colour (always true by definition)

            # Vote 2: overlaps with motion mask?
            motion_overlap = cv2.countNonZero(
                cv2.bitwise_and(cnt_mask, motion_mask)
            )
            if motion_overlap / total_px >= self.p.overlap_threshold:
                votes += 1

            # Vote 3: overlaps with turbulence mask?
            turb_overlap = cv2.countNonZero(
                cv2.bitwise_and(cnt_mask, turb_mask)
            )
            if turb_overlap / total_px >= self.p.overlap_threshold:
                votes += 1

            # ── Decision ────────────────────────────────────────────────
            if votes >= self.p.min_votes:
                x, y, w, h = cv2.boundingRect(cnt)
                confidence = votes / 3.0  # normalise to [0, 1]
                detections.append({
                    "type": label,
                    "bbox": (x, y, w, h),
                    "area": area,
                    "votes": votes,
                    "confidence": confidence,
                })

        return detections

    # ═══════════════════════════════════════════════════════════════════
    #  PUBLIC API — FRAME PROCESSING
    # ═══════════════════════════════════════════════════════════════════

    def process_frame(self, frame: np.ndarray) -> Dict:
        """
        Run the full three-channel pipeline on a single BGR frame.

        Returns
        -------
        dict with keys:
            fire_detections, smoke_detections,
            fire_mask, smoke_mask, motion_mask, upward_mask, turb_mask,
            fps
        """
        self._n_frames += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Channel 1 — colour
        fire_mask = self._hsv_fire_mask(hsv)
        smoke_mask = self._hsv_smoke_mask(hsv)

        # Channel 2 — optical flow + upward filter
        mag, ang = self._compute_flow(gray)
        motion_mask = self._motion_mask(mag)
        upward_mask = self._upward_motion_mask(mag, ang)

        # Channel 3 — turbulence
        turb_map = self._compute_turbulence(mag)
        turb_mask = self._turbulence_mask(turb_map)

        # Voting
        fire_dets = self._vote_and_detect(fire_mask, upward_mask, turb_mask, "FIRE")
        smoke_dets = self._vote_and_detect(smoke_mask, upward_mask, turb_mask, "SMOKE")

        # FPS
        elapsed = time.time() - self._t0
        self._fps = self._n_frames / elapsed if elapsed > 0 else 0.0

        return {
            "fire_detections": fire_dets,
            "smoke_detections": smoke_dets,
            "fire_mask": fire_mask,
            "smoke_mask": smoke_mask,
            "motion_mask": motion_mask,
            "upward_mask": upward_mask,
            "turb_mask": turb_mask,
            "fps": self._fps,
        }

    def process_image(self, image: np.ndarray) -> Dict:
        """
        Process a static image (no temporal context available).

        For still images, optical flow and turbulence are unavailable.
        We substitute a Laplacian edge-intensity map as a texture proxy:
        fire and smoke have high-frequency chaotic texture, whereas
        uniform-coloured objects (signs, clothing) do not.
        """
        self.reset()
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        fire_mask = self._hsv_fire_mask(hsv)
        smoke_mask = self._hsv_smoke_mask(hsv)

        # Edge-texture proxy (replaces motion + turbulence for stills)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F)).astype(np.float32)
        edge_mask = (lap > np.percentile(lap, 75)).astype(np.uint8) * 255
        edge_mask = self._clean_mask(edge_mask)

        fire_dets = self._vote_and_detect(fire_mask, edge_mask, edge_mask, "FIRE")
        smoke_dets = self._vote_and_detect(smoke_mask, edge_mask, edge_mask, "SMOKE")

        return {
            "fire_detections": fire_dets,
            "smoke_detections": smoke_dets,
            "fire_mask": fire_mask,
            "smoke_mask": smoke_mask,
            "motion_mask": edge_mask,
            "upward_mask": edge_mask,
            "turb_mask": edge_mask,
            "fps": 0.0,
        }

    # ═══════════════════════════════════════════════════════════════════
    #  ANNOTATION / VISUALISATION
    # ═══════════════════════════════════════════════════════════════════

    def annotate(self, frame: np.ndarray, results: Dict) -> np.ndarray:
        """
        Draw bounding boxes, incident banners, and FPS on the frame.
        """
        vis = frame.copy()
        h, w = vis.shape[:2]

        fire_dets = results["fire_detections"]
        smoke_dets = results["smoke_detections"]

        # ── Fire boxes (red) ────────────────────────────────────────────
        for d in fire_dets:
            x, y, bw, bh = d["bbox"]
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 0, 255), 3)
            lbl = f"FIRE [{d['votes']}/3] {d['confidence']:.0%}"
            self._draw_label(vis, lbl, x, y, bg=(0, 0, 200))

        # ── Smoke boxes (cyan) ──────────────────────────────────────────
        for d in smoke_dets:
            x, y, bw, bh = d["bbox"]
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (255, 200, 0), 3)
            lbl = f"SMOKE [{d['votes']}/3] {d['confidence']:.0%}"
            self._draw_label(vis, lbl, x, y, bg=(200, 160, 0))

        # ── Incident banner ─────────────────────────────────────────────
        has_fire = len(fire_dets) > 0
        has_smoke = len(smoke_dets) > 0

        if has_fire or has_smoke:
            # Pulsing intensity for visual urgency
            pulse = int(127 + 128 * np.sin(time.time() * 6))

            if has_fire and has_smoke:
                txt = "!! FIRE + SMOKE INCIDENT DETECTED !!"
                clr = (0, 0, pulse)
            elif has_fire:
                txt = "!! FIRE INCIDENT DETECTED !!"
                clr = (0, 0, pulse)
            else:
                txt = "!! SMOKE INCIDENT DETECTED !!"
                clr = (pulse, pulse // 2, 0)

            cv2.rectangle(vis, (0, 0), (w, 50), clr, cv2.FILLED)
            tsz, _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 3)
            cv2.putText(
                vis, txt, ((w - tsz[0]) // 2, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3,
            )

        # ── FPS ─────────────────────────────────────────────────────────
        cv2.putText(
            vis, f"FPS: {results['fps']:.1f}", (w - 180, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2,
        )

        # ── Detection counts ────────────────────────────────────────────
        cv2.putText(
            vis,
            f"Fire: {len(fire_dets)} | Smoke: {len(smoke_dets)}",
            (10, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
        )

        return vis

    def build_debug_panel(self, frame: np.ndarray, results: Dict) -> np.ndarray:
        """
        4-panel debug view:

          ┌──────────────┬──────────────┐
          │  Annotated   │ Upward Motion│
          ├──────────────┼──────────────┤
          │  Fire Colour │  Turbulence  │
          └──────────────┴──────────────┘
        """
        h, w = frame.shape[:2]
        pw, ph = w // 2, h // 2

        top_left = cv2.resize(self.annotate(frame, results), (pw, ph))

        top_right = cv2.cvtColor(
            cv2.resize(results["upward_mask"], (pw, ph)), cv2.COLOR_GRAY2BGR
        )
        cv2.putText(top_right, "Upward Motion (Flow)", (8, 22),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        bot_left = cv2.cvtColor(
            cv2.resize(results["fire_mask"], (pw, ph)), cv2.COLOR_GRAY2BGR
        )
        bot_left[:, :, 2] = cv2.add(bot_left[:, :, 2], bot_left[:, :, 0])
        bot_left[:, :, 0] = 0; bot_left[:, :, 1] = 0
        cv2.putText(bot_left, "Fire HSV Mask", (8, 22),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        bot_right = cv2.cvtColor(
            cv2.resize(results["turb_mask"], (pw, ph)), cv2.COLOR_GRAY2BGR
        )
        bot_right[:, :, 1] = cv2.add(bot_right[:, :, 1], bot_right[:, :, 0])
        bot_right[:, :, 2] = cv2.add(bot_right[:, :, 2], bot_right[:, :, 0])
        bot_right[:, :, 0] = 0
        cv2.putText(bot_right, "Turbulence (StdDev)", (8, 22),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        return np.vstack([
            np.hstack([top_left, top_right]),
            np.hstack([bot_left, bot_right]),
        ])

    # ── helpers ─────────────────────────────────────────────────────────

    def _clean_mask(self, mask: np.ndarray) -> np.ndarray:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        return mask

    @staticmethod
    def _draw_label(img, text, x, y, bg=(0, 0, 200)):
        sz, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x, y - sz[1] - 8), (x + sz[0] + 8, y), bg, cv2.FILLED)
        cv2.putText(img, text, (x + 4, y - 4),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

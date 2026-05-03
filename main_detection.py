"""
═══════════════════════════════════════════════════════════════════════════
  MAIN_DETECTION.PY — Entry Point for the Urban Surveillance Detector
  ────────────────────────────────────────────────────────────────────
  Bridges the three project components:

    src/utils/preprocessor.py   →  loads FireNet images & Bilkent videos
    src/detection/engine.py     →  runs Optical Flow + Turbulence + HSV
    main_detection.py (this)    →  CLI, display loop, result logging

  Usage examples
  ──────────────
    # Process a single Bilkent video
    python main_detection.py --video data/raw/bilkent/fire1.avi

    # Batch-process all videos in a folder
    python main_detection.py --video-dir data/raw/bilkent/

    # Test on FireNet images
    python main_detection.py --image-dir data/raw/firenet/fire/

    # Live webcam demo
    python main_detection.py --webcam

    # Show the 4-panel debug view
    python main_detection.py --video fire.mp4 --debug

    # Tune detection thresholds
    python main_detection.py --video fire.mp4 --turb-thresh 2.5 --votes 3
═══════════════════════════════════════════════════════════════════════════
"""

import os
import sys
import csv
import time
import argparse
from datetime import datetime

import cv2
import numpy as np

# ── Project imports ─────────────────────────────────────────────────────
# Ensure the project root is on sys.path so `src` is importable
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils.preprocessor import FramePreprocessor
from src.detection.engine import IncidentDetectionEngine, DetectionParams


# ═══════════════════════════════════════════════════════════════════════════
#  RESULT LOGGER
# ═══════════════════════════════════════════════════════════════════════════

class ResultLogger:
    """
    Writes per-frame detection results to a CSV log file under
    output/results/logs/.
    """

    def __init__(self, log_dir: str, run_name: str):
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(log_dir, f"{run_name}_{ts}.csv")
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow([
            "frame", "type", "x", "y", "w", "h",
            "area", "votes", "confidence", "fps",
        ])
        self._count = 0

    def log(self, frame_idx: int, detections: list, fps: float):
        for d in detections:
            x, y, w, h = d["bbox"]
            self._writer.writerow([
                frame_idx, d["type"], x, y, w, h,
                d["area"], d["votes"], f"{d['confidence']:.3f}", f"{fps:.1f}",
            ])
            self._count += 1

    def close(self):
        self._file.close()
        print(f"  [LOG] Log saved: {self.path}  ({self._count} detections)")


# ═══════════════════════════════════════════════════════════════════════════
#  VIDEO PROCESSING
# ═══════════════════════════════════════════════════════════════════════════

def process_video(
    video_path: str,
    engine: IncidentDetectionEngine,
    preproc: FramePreprocessor,
    params: DetectionParams,
    debug: bool = False,
    save_output: bool = False,
) -> dict:
    """
    Run detection on a single video file with real-time display.

    Controls
    --------
    q / ESC   →  Quit
    SPACE     →  Pause / Resume
    d         →  Toggle debug 4-panel view

    Returns
    -------
    dict of summary statistics
    """
    basename = os.path.basename(video_path)
    print(f"\n{'=' * 65}")
    print(f"  > Processing: {basename}")
    print(f"{'=' * 65}")

    info = preproc.get_video_info(video_path)
    print(f"  Resolution  : {info['width']}x{info['height']}")
    print(f"  Native FPS  : {info['fps']:.1f}")
    print(f"  Total frames: {info['total_frames']}")
    print(f"  Controls    : [Q] Quit  [SPACE] Pause  [D] Debug view")
    print(f"{'-' * 65}")

    engine.reset()

    # Optional result logger
    log_dir = os.path.join(PROJECT_ROOT, "output", "results", "logs")
    logger = ResultLogger(log_dir, os.path.splitext(basename)[0])

    # Optional video writer
    writer = None
    if save_output:
        out_dir = os.path.join(PROJECT_ROOT, "output", "results", "videos")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"det_{basename}")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            out_path, fourcc, info["fps"],
            (params.display_width, params.display_height),
        )

    stats = {
        "total_frames": 0, "fire_frames": 0, "smoke_frames": 0,
        "max_fire_conf": 0.0, "max_smoke_conf": 0.0,
    }
    paused = False
    show_debug = debug

    for idx, frame in preproc.iter_video_frames(video_path):
        if paused:
            key = cv2.waitKey(50) & 0xFF
            if key == ord(" "):
                paused = False
            elif key in (ord("q"), 27):
                break
            elif key == ord("d"):
                show_debug = not show_debug
            continue

        stats["total_frames"] += 1
        results = engine.process_frame(frame)

        all_dets = results["fire_detections"] + results["smoke_detections"]
        logger.log(idx, all_dets, results["fps"])

        # Update stats
        if results["fire_detections"]:
            stats["fire_frames"] += 1
            mc = max(d["confidence"] for d in results["fire_detections"])
            stats["max_fire_conf"] = max(stats["max_fire_conf"], mc)
        if results["smoke_detections"]:
            stats["smoke_frames"] += 1
            mc = max(d["confidence"] for d in results["smoke_detections"])
            stats["max_smoke_conf"] = max(stats["max_smoke_conf"], mc)

        # Render
        if show_debug:
            display = engine.build_debug_panel(frame, results)
        else:
            display = engine.annotate(frame, results)

        # Progress bar
        if info["total_frames"] > 0:
            prog = idx / info["total_frames"]
            bw = display.shape[1] - 20
            by = display.shape[0] - 6
            cv2.rectangle(display, (10, by), (10 + bw, by + 4), (40, 40, 40), cv2.FILLED)
            cv2.rectangle(display, (10, by), (10 + int(bw * prog), by + 4), (0, 200, 0), cv2.FILLED)

        display = cv2.resize(display, (params.display_width, params.display_height))

        if writer:
            writer.write(display)

        cv2.imshow("Urban Fire & Smoke Detection", display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = True
        elif key == ord("d"):
            show_debug = not show_debug

    if writer:
        writer.release()
        print(f"  [SAVED] Annotated video saved: {out_path}")

    logger.close()

    # Summary
    t = max(1, stats["total_frames"])
    print(f"\n  -- Video Summary --")
    print(f"  Frames processed : {stats['total_frames']}")
    print(f"  Fire incidents   : {stats['fire_frames']} frames ({100*stats['fire_frames']/t:.1f}%)")
    print(f"  Smoke incidents  : {stats['smoke_frames']} frames ({100*stats['smoke_frames']/t:.1f}%)")
    print(f"  Max fire conf    : {stats['max_fire_conf']:.2f}")
    print(f"  Max smoke conf   : {stats['max_smoke_conf']:.2f}")

    return stats


def process_video_directory(
    directory: str,
    engine: IncidentDetectionEngine,
    preproc: FramePreprocessor,
    params: DetectionParams,
    debug: bool = False,
    save_output: bool = False,
) -> dict:
    """Batch-process every video in a directory (e.g. Bilkent VisiFire)."""
    print(f"\n{'=' * 65}")
    print(f"  VIDEO BATCH - {directory}")
    print(f"{'=' * 65}")

    video_files = list(preproc.iter_videos(directory))
    if not video_files:
        print("  [WARNING] No video files found.")
        return {}

    print(f"  Found {len(video_files)} video(s)\n")

    all_stats = {}
    for i, vpath in enumerate(video_files, 1):
        print(f"  [{i}/{len(video_files)}] {os.path.basename(vpath)}")
        s = process_video(vpath, engine, preproc, params, debug, save_output)
        all_stats[os.path.basename(vpath)] = s

    # Aggregate table
    print(f"\n{'=' * 65}")
    print(f"  BATCH RESULTS")
    print(f"{'=' * 65}")
    print(f"  {'File':<30} {'Fire%':>7} {'Smoke%':>7}")
    print(f"  {'-'*44}")
    for name, s in all_stats.items():
        t = max(1, s["total_frames"])
        print(f"  {name:<30} {100*s['fire_frames']/t:>6.1f}% {100*s['smoke_frames']/t:>6.1f}%")

    cv2.destroyAllWindows()
    return all_stats


# ═══════════════════════════════════════════════════════════════════════════
#  IMAGE PROCESSING (FireNet)
# ═══════════════════════════════════════════════════════════════════════════

def process_image_directory(
    directory: str,
    engine: IncidentDetectionEngine,
    preproc: FramePreprocessor,
    params: DetectionParams,
) -> dict:
    """
    Iterate through FireNet (or any) images, display detections,
    and collect statistics.

    Controls
    --------
    Any key  →  Next image
    q / ESC  →  Stop early
    """
    print(f"\n{'=' * 65}")
    print(f"  IMAGE BATCH - {directory}")
    print(f"{'=' * 65}")

    summary = {
        "total": 0, "fire_images": 0, "smoke_images": 0,
        "fire_boxes": 0, "smoke_boxes": 0,
    }

    for path, frame in preproc.iter_images(directory):
        summary["total"] += 1
        results = engine.process_image(frame)

        n_fire = len(results["fire_detections"])
        n_smoke = len(results["smoke_detections"])

        tags = []
        if n_fire:
            summary["fire_images"] += 1
            summary["fire_boxes"] += n_fire
            tags.append(f"FIRE({n_fire})")
        if n_smoke:
            summary["smoke_images"] += 1
            summary["smoke_boxes"] += n_smoke
            tags.append(f"SMOKE({n_smoke})")

        status = " | ".join(tags) if tags else "Clear"
        fname = os.path.basename(path)
        print(f"  [{summary['total']:>5}] {fname:<35} -> {status}")

        vis = engine.annotate(frame, results)
        cv2.putText(vis, fname, (10, 28),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        display = cv2.resize(vis, (params.display_width, params.display_height))
        cv2.imshow("FireNet Image Detection", display)

        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27):
            print("  [User quit]")
            break

    print(f"\n  -- Image Batch Summary --")
    print(f"  Total images      : {summary['total']}")
    print(f"  Fire detected in  : {summary['fire_images']} images ({summary['fire_boxes']} boxes)")
    print(f"  Smoke detected in : {summary['smoke_images']} images ({summary['smoke_boxes']} boxes)")

    cv2.destroyAllWindows()
    return summary


# ═══════════════════════════════════════════════════════════════════════════
#  WEBCAM LIVE DEMO
# ═══════════════════════════════════════════════════════════════════════════

def run_webcam(
    engine: IncidentDetectionEngine,
    params: DetectionParams,
    camera: int = 0,
    debug: bool = False,
):
    """
    Real-time detection on a live webcam feed.

    Controls
    --------
    q / ESC  →  Quit
    d        →  Toggle debug panel
    SPACE    →  Pause / Resume
    """
    print(f"\n{'=' * 65}")
    print(f"  LIVE WEBCAM - Camera {camera}")
    print(f"{'=' * 65}")

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print(f"  [ERROR] Cannot open camera {camera}")
        return

    engine.reset()
    paused = False
    show_debug = debug

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break

            results = engine.process_frame(frame)

            if show_debug:
                display = engine.build_debug_panel(frame, results)
            else:
                display = engine.annotate(frame, results)

            display = cv2.resize(display, (params.display_width, params.display_height))
            cv2.imshow("Urban Fire & Smoke — Live", display)

        key = cv2.waitKey(1 if not paused else 50) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("d"):
            show_debug = not show_debug

    cap.release()
    cv2.destroyAllWindows()


# ═══════════════════════════════════════════════════════════════════════════
#  CLI ARGUMENT PARSER
# ═══════════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Urban Fire & Smoke Incident Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
--- Examples -------------------------------------------------------
  python main_detection.py --video data/raw/bilkent/fire1.avi
  python main_detection.py --video-dir data/raw/bilkent/ --debug
  python main_detection.py --image-dir data/raw/firenet/fire/
  python main_detection.py --webcam
  python main_detection.py --video fire.mp4 --turb-thresh 2.5 --votes 3
--------------------------------------------------------------------
        """,
    )

    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video",     type=str, help="Single video file")
    src.add_argument("--video-dir", type=str, help="Directory of videos  (Bilkent)")
    src.add_argument("--image",     type=str, help="Single image file")
    src.add_argument("--image-dir", type=str, help="Directory of images  (FireNet)")
    src.add_argument("--webcam",    action="store_true", help="Live webcam")

    p.add_argument("--debug",   action="store_true", help="4-panel debug view")
    p.add_argument("--save",    action="store_true", help="Save annotated output video")
    p.add_argument("--camera",  type=int, default=0, help="Webcam index (default 0)")

    # Tuneable thresholds
    g = p.add_argument_group("Tuning")
    g.add_argument("--flow-thresh",  type=float, default=None,
                   help="Motion magnitude threshold         (default 1.5)")
    g.add_argument("--turb-thresh",  type=float, default=None,
                   help="Turbulence StdDev threshold        (default 1.8)")
    g.add_argument("--turb-window",  type=int,   default=None,
                   help="Turbulence window (frames)         (default 10)")
    g.add_argument("--min-area",     type=int,   default=None,
                   help="Minimum contour area (px)          (default 500)")
    g.add_argument("--votes",        type=int,   default=None, choices=[2, 3],
                   help="Min votes to flag incident (2 or 3, default 2)")
    g.add_argument("--upward-tol",   type=float, default=None,
                   help="Upward angle tolerance deg         (default 60)")

    return p


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    args = build_parser().parse_args()

    # ── Build params with CLI overrides ─────────────────────────────────
    params = DetectionParams()
    if args.flow_thresh  is not None: params.flow_mag_threshold       = args.flow_thresh
    if args.turb_thresh  is not None: params.turbulence_std_threshold = args.turb_thresh
    if args.turb_window  is not None: params.turbulence_window        = args.turb_window
    if args.min_area     is not None: params.min_contour_area         = args.min_area
    if args.votes        is not None: params.min_votes                = args.votes
    if args.upward_tol   is not None: params.upward_angle_tolerance_deg = args.upward_tol

    # ── Banner ──────────────────────────────────────────────────────────
    print(f"""
{'=' * 65}
  URBAN FIRE & SMOKE INCIDENT DETECTION
  ------------------------------------------
  Algorithm : Optical Flow  +  Turbulence (StdDev)  +  HSV Colour
  Voting    : {params.min_votes}/3 channels must agree
  Flow thr  : {params.flow_mag_threshold}
  Turb thr  : {params.turbulence_std_threshold}   window: {params.turbulence_window} frames
  Min area  : {params.min_contour_area} px
  Upward tol: {params.upward_angle_tolerance_deg} deg
{'=' * 65}""")

    # ── Instantiate components ──────────────────────────────────────────
    preproc = FramePreprocessor(target_size=None, denoise=True)
    engine = IncidentDetectionEngine(params)

    # ── Dispatch ────────────────────────────────────────────────────────
    if args.video:
        process_video(args.video, engine, preproc, params,
                      debug=args.debug, save_output=args.save)

    elif args.video_dir:
        process_video_directory(args.video_dir, engine, preproc, params,
                                debug=args.debug, save_output=args.save)

    elif args.image:
        # Single image — reuse the image-directory path with a temp wrapper
        img = preproc.load_image(args.image)
        if img is not None:
            results = engine.process_image(img)
            vis = engine.annotate(img, results)
            vis = cv2.resize(vis, (params.display_width, params.display_height))
            cv2.imshow("Detection", vis)
            print(f"  Fire: {len(results['fire_detections'])} | "
                  f"Smoke: {len(results['smoke_detections'])}")
            cv2.waitKey(0)
        else:
            print(f"  [ERROR] Cannot read {args.image}")

    elif args.image_dir:
        process_image_directory(args.image_dir, engine, preproc, params)

    elif args.webcam:
        run_webcam(engine, params, camera=args.camera, debug=args.debug)

    cv2.destroyAllWindows()
    print("\n  [OK] Done.\n")


if __name__ == "__main__":
    main()

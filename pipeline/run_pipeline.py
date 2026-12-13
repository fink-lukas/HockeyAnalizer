"""End-to-end offline hockey broadcast tracking pipeline with player-masked global camera stabilization."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from pipeline.homography import (
    FrameHomography,
    compute_player_masked_camera_motion,
    estimate_frame_homography,
    project_points,
    stabilize_homographies_globally,
)
from pipeline.models import ensure_models, get_device
from pipeline.puck import PuckObservation, build_puck_trajectory
from pipeline.rink_template import IIHF_RINK, is_inside_rink, rink_zone
from pipeline.tracking import (
    TrackDetection,
    classify_teams_whole_clip,
    extract_jersey_feature,
    smooth_player_trajectories,
)


@dataclass
class _RawDetection:
    frame_idx: int
    raw_track_id: int
    role: str  # "player" | "goaltender" | "referee" | "puck"
    bbox: list[float]
    conf: float


def _normalize_role(class_name: str) -> str | None:
    low = class_name.lower().strip()
    if "goaltend" in low or "goalie" in low:
        return "goaltender"
    if "ref" in low:
        return "referee"
    if "player" in low or "skater" in low:
        return "player"
    if "puck" in low:
        return "puck"
    return None


def _ensure_browser_mp4(src_video: Path, dst_video: Path, overwrite: bool = False) -> None:
    """Create a browser-friendly H.264 MP4 copy (faststart) so HTML5 <video> scrubs smoothly."""
    if not overwrite and dst_video.exists() and dst_video.stat().st_size > 1024:
        return
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_video),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(dst_video),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode != 0:
        shutil.copy2(src_video, dst_video)


def _draw_rink_grid_on_frame(frame: np.ndarray, H_r2i: np.ndarray) -> None:
    """Overlay projected IIHF rink lines onto the broadcast frame for visual calibration QA."""
    spec = IIHF_RINK
    lines = [
        ([(30.0, 0.0), (30.0, 30.0)], (0, 0, 220), 2),
        ([(spec.blue_line_m, 0.0), (spec.blue_line_m, 30.0)], (220, 80, 0), 2),
        ([(60.0 - spec.blue_line_m, 0.0), (60.0 - spec.blue_line_m, 30.0)], (220, 80, 0), 2),
        ([(4.0, 1.3), (4.0, 28.7)], (0, 0, 180), 2),
        ([(56.0, 1.3), (56.0, 28.7)], (0, 0, 180), 2),
        ([(8.5, 0.0), (51.5, 0.0)], (0, 200, 140), 2),
        ([(8.5, 30.0), (51.5, 30.0)], (0, 200, 140), 2),
    ]
    overlay = frame.copy()
    h, w = frame.shape[:2]
    for pts_m, color, thick in lines:
        p0, p1 = np.array(pts_m[0]), np.array(pts_m[1])
        ts = np.linspace(0.0, 1.0, 24)
        seg_m = np.array([p0 * (1 - t) + p1 * t for t in ts])
        seg_px = project_points(H_r2i, seg_m)
        valid_px = [
            (int(round(x)), int(round(y)))
            for x, y in seg_px
            if -w * 0.5 <= x <= w * 1.5 and -h * 0.5 <= y <= h * 1.5
        ]
        if len(valid_px) >= 2:
            cv2.polylines(overlay, [np.array(valid_px, dtype=np.int32)], False, color, thick, cv2.LINE_AA)

    dots_m = np.array([[10, 8], [10, 22], [30, 15], [50, 8], [50, 22]], dtype=np.float64)
    dots_px = project_points(H_r2i, dots_m)
    for x, y in dots_px:
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(overlay, (int(x), int(y)), 6, (0, 255, 255), -1)

    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)


def _measure_homography_jitter_cm(
    homographies: list[FrameHomography], img_w: int, img_h: int
) -> float:
    """Measure median 2nd-derivative acceleration jitter (cm/frame^2) of projected image center."""
    pts = []
    center_px = np.array([[img_w * 0.5, img_h * 0.55]], dtype=np.float64)
    for i in range(1, len(homographies) - 1):
        h0, h1, h2 = homographies[i - 1], homographies[i], homographies[i + 1]
        if (
            h0.valid
            and h1.valid
            and h2.valid
            and h0.segment_id == h1.segment_id == h2.segment_id
            and h0.H_img_to_rink is not None
            and h1.H_img_to_rink is not None
            and h2.H_img_to_rink is not None
        ):
            p0 = project_points(h0.H_img_to_rink, center_px)[0]
            p1 = project_points(h1.H_img_to_rink, center_px)[0]
            p2 = project_points(h2.H_img_to_rink, center_px)[0]
            # 2nd difference = deviation from smooth linear camera pan (pure jitter!)
            accel = np.linalg.norm(p2 - 2.0 * p1 + p0)
            pts.append(float(accel) * 100.0)
    return round(float(np.median(pts)), 2) if pts else 0.0


def run_pipeline(
    video_path: Path,
    out_dir: Path,
    *,
    max_frames: int | None = None,
    kp_conf: float = 0.38,
    det_conf: float = 0.25,
    render_debug: bool = True,
    progress_cb=None,
) -> Path:
    """Execute the full offline tracking pipeline and write tracks.json + source.mp4 (+ optional debug.mp4)."""
    t0 = time.time()
    video_path = Path(video_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def _report(stage: str, pct: float, detail: str = "") -> None:
        print(f"[{pct:5.1f}%] {stage}: {detail}")
        if progress_cb:
            progress_cb(stage, pct, detail)

    _report("init", 2.0, f"Loading models on {get_device()}")
    rink_pt, det_pt = ensure_models()
    device = get_device()

    rink_model = YOLO(str(rink_pt))
    tracker_model = YOLO(str(det_pt))
    track_class_ids = [
        int(cid)
        for cid, cname in tracker_model.names.items()
        if _normalize_role(str(cname)) is not None
    ]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames is not None:
        total_frames = min(total_frames, max_frames) if total_frames > 0 else max_frames
    cap.release()

    _report("video", 5.0, f"{video_path.name} ({img_w}x{img_h} @ {fps:.2f} fps, {total_frames} frames)")

    # --- Pass 1: Joint Detection/Tracking (BoT-SORT) + Rink Keypoint Detection ---
    _report("detect", 8.0, "Running player/puck tracking and 56-keypoint rink detection")
    raw_homographies: list[FrameHomography] = []
    raw_dets_by_frame: dict[int, list[_RawDetection]] = defaultdict(list)
    player_boxes_by_frame: dict[int, list[list[float]]] = defaultdict(list)
    raw_jersey_samples: dict[int, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)

    cap = cv2.VideoCapture(str(video_path))
    prev_small_gray = None
    f_idx = 0
    cut_epoch = 0

    while True:
        ok, frame = cap.read()
        if not ok or (max_frames is not None and f_idx >= max_frames):
            break

        # Fast inline cut check so BoT-SORT resets cleanly across hard cuts
        small_gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev_small_gray is not None and float(np.mean(np.abs(small_gray - prev_small_gray))) > 24.0:
            tracker_model = YOLO(str(det_pt))
            cut_epoch += 1
        prev_small_gray = small_gray

        # 1a. Rink keypoints
        rink_res = rink_model.predict(frame, conf=kp_conf, device=device, verbose=False)[0]
        kps_xyc = None
        if rink_res.keypoints is not None and len(rink_res.keypoints.data) > 0:
            kps_xyc = rink_res.keypoints.data[0].detach().cpu().numpy()
        raw_homographies.append(
            estimate_frame_homography(f_idx, kps_xyc, img_w, img_h, conf_thresh=kp_conf, spec=IIHF_RINK)
        )

        # 1b. Player/goalie/ref/puck tracking
        det_res = tracker_model.track(
            frame,
            persist=True,
            tracker="botsort.yaml",
            classes=track_class_ids,
            conf=det_conf,
            iou=0.5,
            device=device,
            verbose=False,
        )[0]

        if det_res.boxes is not None and len(det_res.boxes) > 0:
            xyxy = det_res.boxes.xyxy.detach().cpu().numpy()
            confs = det_res.boxes.conf.detach().cpu().numpy()
            clss = det_res.boxes.cls.detach().cpu().numpy().astype(int)
            ids = (
                det_res.boxes.id.detach().cpu().numpy().astype(int)
                if det_res.boxes.id is not None
                else np.arange(len(xyxy)) + 100000 + f_idx * 50
            )
            names = det_res.names

            for box, conf, cls_id, tid in zip(xyxy, confs, clss, ids):
                role = _normalize_role(str(names.get(int(cls_id), "")))
                if role is None:
                    continue
                bbox = [float(v) for v in box]
                epoch_tid = int(cut_epoch * 10000 + int(tid))
                raw_dets_by_frame[f_idx].append(_RawDetection(f_idx, epoch_tid, role, bbox, float(conf)))

                if role != "puck":
                    player_boxes_by_frame[f_idx].append(bbox)
                    if role in ("player", "goaltender") and len(raw_jersey_samples[epoch_tid]) < 16:
                        if float(conf) >= 0.45 and (f_idx % 3 == 0 or len(raw_jersey_samples[epoch_tid]) < 4):
                            sample = extract_jersey_feature(frame, bbox)
                            if sample is not None:
                                raw_jersey_samples[epoch_tid].append(sample)

        f_idx += 1
        if total_frames > 0 and f_idx % 50 == 0:
            _report("detect", 8.0 + 48.0 * (f_idx / total_frames), f"Frame {f_idx}/{total_frames}")
    cap.release()
    actual_frames = len(raw_homographies)

    # --- Pass 2: Player-Masked Static-Ad Camera Motion Tracking ---
    _report("stabilize", 58.0, "Tracking static arena/ad texture with players masked out")
    inter_M, scene_cuts = compute_player_masked_camera_motion(
        video_path, player_boxes_by_frame, max_frames=actual_frames
    )

    # --- Pass 3: Global Reference-Frame Homography Stabilization ---
    _report("stabilize", 72.0, "Solving globally stabilized camera trajectories per shot")
    raw_jitter_cm = _measure_homography_jitter_cm(
        [
            FrameHomography(
                fh.frame_idx,
                fh.valid,
                0,
                fh.H_img_to_rink,
                fh.H_rink_to_img,
                fh.reproj_err_px,
                fh.num_keypoints,
                fh.num_inliers,
            )
            for fh in raw_homographies
        ],
        img_w,
        img_h,
    )
    smoothed_homographies = stabilize_homographies_globally(
        raw_homographies,
        inter_M,
        scene_cuts,
        player_boxes_by_frame,
        img_w,
        img_h,
        fps=fps,
        spec=IIHF_RINK,
    )
    stab_jitter_cm = _measure_homography_jitter_cm(smoothed_homographies, img_w, img_h)

    valid_frames = {fh.frame_idx for fh in smoothed_homographies if fh.valid}
    segment_by_frame = {fh.frame_idx: fh.segment_id for fh in smoothed_homographies if fh.valid}
    coverage_pct = 100.0 * len(valid_frames) / max(actual_frames, 1)
    _report(
        "stabilize",
        78.0,
        f"Stabilized {len(valid_frames)}/{actual_frames} frames ({coverage_pct:.1f}%) | "
        f"jitter {raw_jitter_cm}cm -> {stab_jitter_cm}cm | {len(scene_cuts)} shot breaks",
    )

    # --- Pass 4: Project Skates & Puck through Stabilized H(t), Cluster Teams, Smooth Tracks ---
    _report("postprocess", 82.0, "Projecting skates, clustering teams, and smoothing 2D tracks")
    all_detections: list[TrackDetection] = []
    puck_obs_by_frame: dict[int, list[PuckObservation]] = defaultdict(list)

    for f_idx in range(actual_frames):
        fh = smoothed_homographies[f_idx]
        if not fh.valid or fh.H_img_to_rink is None:
            continue

        for rd in raw_dets_by_frame.get(f_idx, []):
            x1, y1, x2, y2 = rd.bbox
            if rd.role == "puck":
                px, py = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                rx, ry = project_points(fh.H_img_to_rink, np.array([px, py]))
                puck_obs_by_frame[f_idx].append(
                    PuckObservation(f_idx, float(rx), float(ry), rd.conf, rd.bbox)
                )
                continue

            skate_x = (x1 + x2) * 0.5
            skate_y = y2 - 0.03 * (y2 - y1)
            rx, ry = project_points(fh.H_img_to_rink, np.array([skate_x, skate_y]))

            if not is_inside_rink(float(rx), float(ry), spec=IIHF_RINK, margin=1.35):
                continue

            all_detections.append(
                TrackDetection(
                    frame_idx=f_idx,
                    track_id=rd.raw_track_id,
                    role=rd.role,
                    bbox=rd.bbox,
                    conf=rd.conf,
                    x_m=float(rx),
                    y_m=float(ry),
                    segment_id=fh.segment_id,
                )
            )

    teams_meta = classify_teams_whole_clip(all_detections, raw_jersey_samples, spec=IIHF_RINK)
    smooth_player_trajectories(
        all_detections,
        fps=fps,
        savgol_window=max(7, int(round(fps * 0.35)) | 1),
        spec=IIHF_RINK,
    )
    puck_traj = build_puck_trajectory(
        puck_obs_by_frame, valid_frames, segment_by_frame, fps=fps, spec=IIHF_RINK
    )

    dets_by_frame: dict[int, list[TrackDetection]] = defaultdict(list)
    for d in all_detections:
        dets_by_frame[d.frame_idx].append(d)

    zone_counts = {"left": 0, "neutral": 0, "right": 0}
    max_speed_home = 0.0
    max_speed_away = 0.0
    reproj_errs = [fh.reproj_err_px for fh in smoothed_homographies if fh.valid and fh.reproj_err_px >= 0]

    for f_idx in valid_frames:
        f_dets = [d for d in dets_by_frame[f_idx] if d.role == "player"]
        if f_dets:
            mean_x = float(np.mean([d.x_m for d in f_dets]))
            zone_counts[rink_zone(mean_x)] += 1
        for d in f_dets:
            if d.team == "home":
                max_speed_home = max(max_speed_home, d.speed_kmh)
            elif d.team == "away":
                max_speed_away = max(max_speed_away, d.speed_kmh)

    total_z = max(1, sum(zone_counts.values()))
    zone_pct = {k: round(100.0 * v / total_z, 1) for k, v in zone_counts.items()}

    _report("encode", 87.0, "Preparing browser-playable source video")
    browser_video = out_dir / "source.mp4"
    _ensure_browser_mp4(video_path, browser_video)

    debug_video_name = None
    if render_debug:
        _report("debug", 91.0, "Rendering calibration & tracking QA overlay video")
        raw_debug = out_dir / "_debug_raw.mp4"
        final_debug = out_dir / "debug.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_debug), fourcc, fps, (img_w, img_h))

        def _hex_to_bgr(hx: str) -> tuple[int, int, int]:
            hx = hx.lstrip("#")
            return (int(hx[4:6], 16), int(hx[2:4], 16), int(hx[0:2], 16))

        team_bgr = {k: _hex_to_bgr(v["color"]) for k, v in teams_meta.items()}

        cap = cv2.VideoCapture(str(video_path))
        for f_idx in range(actual_frames):
            ok, frame = cap.read()
            if not ok:
                break
            fh = smoothed_homographies[f_idx]
            if fh.valid and fh.H_rink_to_img is not None:
                _draw_rink_grid_on_frame(frame, fh.H_rink_to_img)
                if fh.raw_keypoints:
                    for _, kx, ky, _ in fh.raw_keypoints:
                        cv2.circle(frame, (int(kx), int(ky)), 4, (0, 255, 0), -1)
                for d in dets_by_frame[f_idx]:
                    col = team_bgr.get(d.team, (200, 200, 200))
                    x1, y1, x2, y2 = [int(round(v)) for v in d.bbox]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                    tag = f"#{d.track_id % 1000}" + (
                        " G" if d.role == "goaltender" else " R" if d.role == "referee" else ""
                    )
                    cv2.putText(
                        frame, tag, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA
                    )
                if f_idx in puck_traj:
                    pk = puck_traj[f_idx]
                    ppx = project_points(fh.H_rink_to_img, np.array([pk.x_m, pk.y_m]))
                    if 0 <= ppx[0] < img_w and 0 <= ppx[1] < img_h:
                        cv2.circle(frame, (int(ppx[0]), int(ppx[1])), 8, (0, 140, 255), 2)
                status_txt = (
                    f"STABILIZED (AD-LOCKED) | seg={fh.segment_id}"
                    if fh.interpolated
                    else f"STABILIZED | inliers={fh.num_inliers} | err={fh.reproj_err_px:.1f}px"
                )
                cv2.putText(
                    frame, status_txt, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 160), 2, cv2.LINE_AA
                )
            else:
                cv2.putText(
                    frame,
                    "NON-MAIN CAM / UNCALIBRATED",
                    (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    (0, 80, 255),
                    2,
                    cv2.LINE_AA,
                )
            writer.write(frame)
        cap.release()
        writer.release()
        _ensure_browser_mp4(raw_debug, final_debug, overwrite=True)
        raw_debug.unlink(missing_ok=True)
        debug_video_name = "debug.mp4"

    frames_json = []
    for f_idx in range(actual_frames):
        fh = smoothed_homographies[f_idx]
        players_out = [
            {
                "id": d.track_id,
                "role": d.role,
                "team": d.team,
                "x": round(d.x_m, 2),
                "y": round(d.y_m, 2),
                "speed_kmh": round(d.speed_kmh, 1),
                "conf": round(d.conf, 2),
                "bbox": [round(v, 1) for v in d.bbox],
            }
            for d in dets_by_frame[f_idx]
        ]
        puck_out = None
        if f_idx in puck_traj:
            pk = puck_traj[f_idx]
            puck_out = {
                "x": round(pk.x_m, 2),
                "y": round(pk.y_m, 2),
                "conf": round(pk.conf, 2),
                "interpolated": pk.interpolated,
                "speed_kmh": round(pk.speed_kmh, 1),
            }
        frames_json.append(
            {
                "frame": f_idx,
                "t": round(f_idx / fps, 3),
                "valid": fh.valid,
                "segment": fh.segment_id,
                "interpolated_h": fh.interpolated,
                "reproj_err_px": round(fh.reproj_err_px, 1) if fh.reproj_err_px >= 0 else None,
                "players": players_out,
                "puck": puck_out,
            }
        )

    elapsed = round(time.time() - t0, 1)
    payload = {
        "clip_id": out_dir.name,
        "source_name": video_path.name,
        "video_file": "source.mp4",
        "debug_video_file": debug_video_name,
        "fps": round(fps, 3),
        "width": img_w,
        "height": img_h,
        "total_frames": actual_frames,
        "duration_s": round(actual_frames / fps, 2),
        "rink": {
            "standard": IIHF_RINK.name,
            "length_m": IIHF_RINK.length_m,
            "width_m": IIHF_RINK.width_m,
            "corner_radius_m": IIHF_RINK.corner_radius_m,
            "goal_line_m": IIHF_RINK.goal_line_m,
            "blue_line_m": IIHF_RINK.blue_line_m,
        },
        "teams": teams_meta,
        "summary": {
            "valid_frames": len(valid_frames),
            "coverage_pct": round(coverage_pct, 1),
            "median_reproj_err_px": round(float(np.median(reproj_errs)), 1) if reproj_errs else None,
            "raw_jitter_cm": raw_jitter_cm,
            "stabilized_jitter_cm": stab_jitter_cm,
            "puck_frames": len(puck_traj),
            "puck_coverage_pct": round(100.0 * len(puck_traj) / max(1, len(valid_frames)), 1),
            "unique_tracks": len({d.track_id for d in all_detections}),
            "zone_pct": zone_pct,
            "max_speed_home_kmh": round(max_speed_home, 1),
            "max_speed_away_kmh": round(max_speed_away, 1),
            "processing_time_s": elapsed,
        },
        "frames": frames_json,
    }

    tracks_path = out_dir / "tracks.json"
    tracks_path.write_text(json.dumps(payload), encoding="utf-8")
    _report("done", 100.0, f"Wrote {tracks_path} in {elapsed}s")
    return tracks_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HockeyAnalyzer offline tracking pipeline.")
    parser.add_argument("video", type=Path, help="Input broadcast video file (.mp4/.mkv/.mov)")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: data/runs/<stem>)")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit for quick tests")
    parser.add_argument("--no-debug", action="store_true", help="Skip rendering QA overlay video")
    args = parser.parse_args()

    out_dir = args.out or (Path("data/runs") / args.video.stem)
    run_pipeline(
        args.video,
        out_dir,
        max_frames=args.max_frames,
        render_debug=not args.no_debug,
    )


if __name__ == "__main__":
    main()

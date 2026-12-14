"""End-to-end offline hockey broadcast tracking pipeline with player-masked global camera stabilization."""

from __future__ import annotations

import argparse
import pickle
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from pipeline.homography import (
    FrameHomography,
    compute_player_masked_camera_motion,
    estimate_frame_homography,
)
from pipeline.models import ensure_models, get_device
from pipeline.recalibrate import CACHE_FILENAME, build_tracks_payload_from_cache
from pipeline.rink_template import IIHF_RINK
from pipeline.tracking import extract_jersey_feature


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
    """Create a browser-friendly, zero-PTS, short-GOP H.264 MP4 copy (using NVENC when available)."""
    if not overwrite and dst_video.exists() and dst_video.stat().st_size > 1024:
        return
    common_tail = [
        "-g",
        "12",
        "-bf",
        "0",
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
    nvenc_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_video),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-vf",
        "setpts=PTS-STARTPTS",
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p4",
        "-cq",
        "22",
        *common_tail,
    ]
    res = subprocess.run(nvenc_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode == 0 and dst_video.exists() and dst_video.stat().st_size > 1024:
        return
    cpu_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_video),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-vf",
        "setpts=PTS-STARTPTS",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "21",
        "-keyint_min",
        "12",
        *common_tail,
    ]
    res = subprocess.run(cpu_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode != 0:
        shutil.copy2(src_video, dst_video)


def run_pipeline(
    video_path: Path,
    out_dir: Path,
    *,
    max_frames: int | None = None,
    kp_conf: float = 0.38,
    det_conf: float = 0.25,
    arena_id: str | None = None,
    render_debug: bool = False,
    progress_cb=None,
) -> Path:
    """Run GPU detection + player-masked camera motion + global stabilization, caching for instant recalibration."""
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

    rink_model = YOLO(str(rink_pt)) if not arena_id else None
    tracker_model = YOLO(str(det_pt))
    use_fp16 = device.startswith("cuda")
    yolo_extra = {"quantize": "fp16"} if use_fp16 else {}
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

    # --- Pass 1: Batched GPU Detection + BoT-SORT Tracking (+ 56-kp Rink Keypoints when no arena) ---
    _report("detect", 8.0, "Running batched GPU player/puck detection & BoT-SORT tracking")
    from types import SimpleNamespace
    import yaml
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.utils import ROOT as ULTRALYTICS_ROOT

    bot_cfg = yaml.safe_load((ULTRALYTICS_ROOT / "cfg/trackers/botsort.yaml").read_text())
    bot_cfg["frame_rate"] = max(1, int(round(fps)))
    # Skip BoT-SORT's redundant CPU sparseOptFlow GMC (5x faster; Pass 2 + DINOv2 2D stitching handle camera motion)
    bot_cfg["gmc_method"] = "none"
    tracker = BOTSORT(SimpleNamespace(**bot_cfg))

    raw_homographies: list[FrameHomography] = []
    raw_dets_by_frame: dict[int, list[dict]] = defaultdict(list)
    player_boxes_by_frame: dict[int, list[list[float]]] = defaultdict(list)
    raw_jersey_samples: dict[int, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)

    cap = cv2.VideoCapture(str(video_path))
    prev_small_gray = None
    f_idx = 0
    cut_epoch = 0
    report_every = max(50, min(500, (total_frames // 40) if total_frames > 0 else 200))
    BATCH_SIZE = 16

    def _process_batch(batch_imgs: list[np.ndarray], batch_fidxs: list[int]) -> None:
        nonlocal prev_small_gray, cut_epoch
        if not batch_imgs:
            return
        if rink_model is not None:
            rink_preds = rink_model.predict(
                batch_imgs, conf=kp_conf, device=device, verbose=False, **yolo_extra
            )
        else:
            rink_preds = [None] * len(batch_imgs)

        det_preds = tracker_model.predict(
            batch_imgs,
            classes=track_class_ids,
            conf=det_conf,
            iou=0.5,
            device=device,
            verbose=False,
            **yolo_extra,
        )

        for frame, fi, rink_res, det_res in zip(batch_imgs, batch_fidxs, rink_preds, det_preds):
            small_gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev_small_gray is not None and float(np.mean(np.abs(small_gray - prev_small_gray))) > 24.0:
                tracker.reset()
                cut_epoch += 1
            prev_small_gray = small_gray

            if rink_res is not None:
                kps_xyc = None
                if rink_res.keypoints is not None and len(rink_res.keypoints.data) > 0:
                    kps_xyc = rink_res.keypoints.data[0].detach().cpu().numpy()
                raw_homographies.append(
                    estimate_frame_homography(fi, kps_xyc, img_w, img_h, conf_thresh=kp_conf, spec=IIHF_RINK)
                )
            else:
                raw_homographies.append(
                    FrameHomography(fi, False, -1, None, None, 999.0, 0, 0, raw_keypoints=[])
                )

            boxes_cpu = det_res.boxes.cpu() if det_res.boxes is not None else None
            names = det_res.names
            if boxes_cpu is not None and len(boxes_cpu) > 0:
                tracked = tracker.update(boxes_cpu, frame)
                # tracked rows: [x1, y1, x2, y2, track_id, conf, cls, orig_idx]
                used_orig = set()
                for row in tracked:
                    x1, y1, x2, y2, tid, conf, cls_id = row[:7]
                    if len(row) >= 8:
                        used_orig.add(int(row[7]))
                    role = _normalize_role(str(names.get(int(cls_id), "")))
                    if role is None:
                        continue
                    bbox = [float(x1), float(y1), float(x2), float(y2)]
                    epoch_tid = int(cut_epoch * 100000 + int(tid))
                    raw_dets_by_frame[fi].append(
                        {
                            "frame_idx": fi,
                            "raw_track_id": epoch_tid,
                            "role": role,
                            "bbox": bbox,
                            "conf": float(conf),
                        }
                    )
                    if role != "puck":
                        player_boxes_by_frame[fi].append(bbox)
                        if role in ("player", "goaltender") and len(raw_jersey_samples[epoch_tid]) < 16:
                            if float(conf) >= 0.45 and (fi % 3 == 0 or len(raw_jersey_samples[epoch_tid]) < 4):
                                sample = extract_jersey_feature(frame, bbox)
                                if sample is not None:
                                    raw_jersey_samples[epoch_tid].append(sample)

                # Also keep un-tracked puck detections (pucks don't need BoT-SORT persistence)
                xyxy_all = boxes_cpu.xyxy.numpy()
                confs_all = boxes_cpu.conf.numpy()
                clss_all = boxes_cpu.cls.numpy().astype(int)
                for oi, (bx, cf, cid) in enumerate(zip(xyxy_all, confs_all, clss_all)):
                    if oi in used_orig:
                        continue
                    role = _normalize_role(str(names.get(int(cid), "")))
                    if role == "puck":
                        raw_dets_by_frame[fi].append(
                            {
                                "frame_idx": fi,
                                "raw_track_id": int(cut_epoch * 100000 + 90000 + oi),
                                "role": "puck",
                                "bbox": [float(v) for v in bx],
                                "conf": float(cf),
                            }
                        )
            else:
                tracker.update(boxes_cpu, frame)

    batch_imgs: list[np.ndarray] = []
    batch_fidxs: list[int] = []
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames is not None and f_idx >= max_frames):
            break
        batch_imgs.append(frame)
        batch_fidxs.append(f_idx)
        f_idx += 1
        if len(batch_imgs) >= BATCH_SIZE:
            _process_batch(batch_imgs, batch_fidxs)
            batch_imgs.clear()
            batch_fidxs.clear()
            if total_frames > 0 and (f_idx % report_every) < BATCH_SIZE:
                _report("detect", 8.0 + 52.0 * (f_idx / total_frames), f"Frame {f_idx}/{total_frames}")
    if batch_imgs:
        _process_batch(batch_imgs, batch_fidxs)
    cap.release()
    actual_frames = len(raw_homographies)

    # --- Pass 2: Player-Masked Static-Ad Camera Motion Tracking ---
    _report("stabilize", 62.0, "Tracking static arena/ad texture with players masked out")
    inter_M, scene_cuts = compute_player_masked_camera_motion(
        video_path, player_boxes_by_frame, max_frames=actual_frames
    )

    # Save reusable cache so user manual anchor edits recalibrate in < 1 second!
    _report("cache", 78.0, "Saving detection & camera-motion cache for instant anchor recalibration")
    cache = {
        "source_name": video_path.name,
        "fps": fps,
        "width": img_w,
        "height": img_h,
        "actual_frames": actual_frames,
        "raw_homographies": raw_homographies,
        "inter_M": inter_M,
        "scene_cuts": scene_cuts,
        "raw_dets_by_frame": dict(raw_dets_by_frame),
        "player_boxes_by_frame": dict(player_boxes_by_frame),
        "raw_jersey_samples": dict(raw_jersey_samples),
    }
    with (out_dir / CACHE_FILENAME).open("wb") as fp:
        pickle.dump(cache, fp, protocol=pickle.HIGHEST_PROTOCOL)

    _report("encode", 85.0, "Preparing browser-playable source video")
    _ensure_browser_mp4(video_path, out_dir / "source.mp4")

    _report("solve", 92.0, "Solving stabilized homographies, projecting players, and scoring physics health")
    arena_homs = None
    if arena_id:
        from pipeline.arena_memory import load_arena_views, localize_video_against_arena

        views = load_arena_views(arena_id)
        if views:
            arena_stride = 12 if actual_frames > 4000 else 6
            _report(
                "arena",
                88.0,
                f"Localizing against Arena Visual Memory '{arena_id}' ({len(views)} views, stride={arena_stride})",
            )
            arena_homs = localize_video_against_arena(
                out_dir / "source.mp4",
                views,
                cache["player_boxes_by_frame"],
                actual_frames,
                stride=arena_stride,
                arena_id=arena_id,
            )
            cache["arena_homographies"] = arena_homs
            cache["arena_id"] = arena_id
            with (out_dir / CACHE_FILENAME).open("wb") as fp:
                pickle.dump(cache, fp, protocol=pickle.HIGHEST_PROTOCOL)

    elapsed = round(time.time() - t0, 1)
    payload = build_tracks_payload_from_cache(
        out_dir, cache, processing_time_s=elapsed, arena_homographies=arena_homs, arena_id=arena_id
    )
    s = payload["summary"]
    _report(
        "done",
        100.0,
        f"Done in {elapsed}s | cov={s['coverage_pct']}% | jitter {s['raw_jitter_cm']}cm -> "
        f"{s['stabilized_jitter_cm']}cm | health good={s['health']['good_pct']}% warn={s['health']['warn_pct']}% bad={s['health']['bad_pct']}%",
    )
    return out_dir / "tracks.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HockeyAnalyzer offline tracking pipeline.")
    parser.add_argument("video", type=Path, help="Input broadcast video file (.mp4/.mkv/.mov)")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: data/runs/<stem>)")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit for quick tests")
    parser.add_argument("--arena", type=str, default=None, help="Optional Arena Profile ID for zero-drift RootSIFT localization")
    args = parser.parse_args()

    out_dir = args.out or (Path("data/runs") / args.video.stem)
    run_pipeline(args.video, out_dir, max_frames=args.max_frames, arena_id=args.arena)


if __name__ == "__main__":
    main()

"""Sub-second recalibration from cached detections & camera motion using user manual anchor keyframes."""

from __future__ import annotations

import json
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.homography import (
    FrameHomography,
    ManualAnchor,
    project_points,
    stabilize_homographies_globally,
)
from pipeline.physics import evaluate_calibration_health
from pipeline.puck import PuckObservation, build_puck_trajectory
from pipeline.rink_template import IIHF_RINK, is_inside_rink, rink_zone
from pipeline.tracking import (
    TrackDetection,
    classify_roles_and_teams,
    deduplicate_frame_detections,
    interpolate_player_gaps,
    smooth_player_trajectories,
    split_teleported_tracks,
    stitch_tracks_in_rink_space,
)

CACHE_FILENAME = "pipeline_cache.pkl"
ANCHORS_FILENAME = "anchors.json"


def _measure_homography_jitter_cm(
    homographies: list[FrameHomography], img_w: int, img_h: int
) -> float:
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
            pts.append(float(np.linalg.norm(p2 - 2.0 * p1 + p0)) * 100.0)
    return round(float(np.median(pts)), 2) if pts else 0.0


def load_manual_anchors(out_dir: Path) -> list[ManualAnchor]:
    from pipeline.ptz_camera import LineCorrespondence

    anchors_file = out_dir / ANCHORS_FILENAME
    if not anchors_file.exists():
        return []
    raw = json.loads(anchors_file.read_text(encoding="utf-8"))
    out: list[ManualAnchor] = []
    for item in raw:
        pairs = [
            (float(p["img_x"]), float(p["img_y"]), float(p["rink_x"]), float(p["rink_y"]))
            for p in item.get("points", [])
        ]
        lines = [
            LineCorrespondence(
                line_id=str(ln["line_id"]),
                img_x1=float(ln["img_x1"]),
                img_y1=float(ln["img_y1"]),
                img_x2=float(ln["img_x2"]),
                img_y2=float(ln["img_y2"]),
            )
            for ln in item.get("lines", [])
        ]
        if len(pairs) + len(lines) >= 4 or (len(pairs) >= 2 and len(lines) >= 2):
            out.append(ManualAnchor(frame_idx=int(item["frame"]), correspondences=pairs, lines=lines))
    return out


def save_manual_anchors(out_dir: Path, anchors_raw: list[dict[str, Any]]) -> None:
    anchors_file = out_dir / ANCHORS_FILENAME
    anchors_file.write_text(json.dumps(anchors_raw, indent=2), encoding="utf-8")


def build_tracks_payload_from_cache(
    out_dir: Path,
    cache: dict[str, Any],
    manual_anchors: list[ManualAnchor] | None = None,
    processing_time_s: float = 0.0,
    arena_homographies: list[FrameHomography] | None = None,
    arena_id: str | None = None,
) -> dict[str, Any]:
    """Solve stabilized homographies, project cached detections, score physics health, and write tracks.json."""
    t0 = time.time()
    fps: float = cache["fps"]
    img_w: int = cache["width"]
    img_h: int = cache["height"]
    actual_frames: int = cache["actual_frames"]
    # Prefer Arena Visual Memory homographies when present (0.5px RootSIFT static-ad lock!)
    using_arena = arena_homographies is not None or cache.get("arena_homographies") is not None
    base_homographies: list[FrameHomography] = (
        arena_homographies
        if arena_homographies is not None
        else cache.get("arena_homographies") or cache["raw_homographies"]
    )
    active_arena_id = arena_id if arena_id is not None else cache.get("arena_id")
    arena_tripod_pos = None
    if using_arena and active_arena_id:
        from pipeline.arena_memory import load_arena_tripod

        arena_tripod_pos = load_arena_tripod(active_arena_id)
    inter_M: dict[int, np.ndarray] = cache["inter_M"]
    scene_cuts: set[int] = cache["scene_cuts"]
    raw_dets_by_frame: dict[int, list[dict[str, Any]]] = cache["raw_dets_by_frame"]
    player_boxes_by_frame: dict[int, list[list[float]]] = cache["player_boxes_by_frame"]
    raw_jersey_samples: dict[int, list[tuple[np.ndarray, np.ndarray]]] = cache["raw_jersey_samples"]

    anchors = manual_anchors if manual_anchors is not None else load_manual_anchors(out_dir)
    manual_frames = {a.frame_idx for a in anchors}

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
            for fh in base_homographies
        ],
        img_w,
        img_h,
    )

    smoothed_homographies = stabilize_homographies_globally(
        base_homographies,
        inter_M,
        scene_cuts,
        player_boxes_by_frame,
        img_w,
        img_h,
        fps=fps,
        spec=IIHF_RINK,
        manual_anchors=anchors,
        is_arena_source=using_arena,
        arena_tripod_pos=arena_tripod_pos,
    )
    stab_jitter_cm = _measure_homography_jitter_cm(smoothed_homographies, img_w, img_h)

    valid_frames = {fh.frame_idx for fh in smoothed_homographies if fh.valid}
    segment_by_frame = {fh.frame_idx: fh.segment_id for fh in smoothed_homographies if fh.valid}
    coverage_pct = 100.0 * len(valid_frames) / max(actual_frames, 1)

    all_detections: list[TrackDetection] = []
    puck_obs_by_frame: dict[int, list[PuckObservation]] = defaultdict(list)

    for f_idx in range(actual_frames):
        fh = smoothed_homographies[f_idx]
        if not fh.valid or fh.H_img_to_rink is None:
            continue
        for rd in raw_dets_by_frame.get(f_idx, []):
            x1, y1, x2, y2 = rd["bbox"]
            if rd["role"] == "puck":
                px, py = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                rx, ry = project_points(fh.H_img_to_rink, np.array([px, py]))
                puck_obs_by_frame[f_idx].append(
                    PuckObservation(f_idx, float(rx), float(ry), rd["conf"], rd["bbox"])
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
                    track_id=rd["raw_track_id"],
                    role=rd["role"],
                    bbox=rd["bbox"],
                    conf=rd["conf"],
                    x_m=float(rx),
                    y_m=float(ry),
                    segment_id=fh.segment_id,
                )
            )

    # Lazy-compute & cache DINOv2 + ice-masked visual track appearances (~0.6s on GPU once per clip!)
    track_appearances: dict[int, dict[str, Any]] | None = cache.get("track_appearances")
    if not track_appearances and (out_dir / "source.mp4").exists() and raw_dets_by_frame:
        try:
            from pipeline.appearance import extract_track_appearances

            track_appearances = extract_track_appearances(out_dir / "source.mp4", raw_dets_by_frame)
            if track_appearances:
                cache["track_appearances"] = track_appearances
                cache_path = out_dir / CACHE_FILENAME
                if cache_path.exists():
                    with cache_path.open("wb") as fp:
                        pickle.dump(cache, fp, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            track_appearances = None

    # 0. Deduplicate overlapping cross-class boxes & banner-sliced referees before tracking
    all_detections = deduplicate_frame_detections(all_detections, post_interp=False)

    # 1. Split any BoT-SORT single-frame ID-swap teleports on the 2D rink BEFORE role/team voting
    all_detections, parent_map = split_teleported_tracks(all_detections, fps=fps)

    # 2. Unified DINOv2 + ice-masked color role (Player/Goalie/Referee) and Home/Away team classifier
    teams_meta = classify_roles_and_teams(
        all_detections,
        track_appearances,
        raw_jersey_samples,
        fps=fps,
        spec=IIHF_RINK,
        parent_map=parent_map,
    )

    # Evaluate physics health BEFORE stitching/smoothing so raw homography anomalies are caught honestly!
    health_list, health_summary = evaluate_calibration_health(
        smoothed_homographies,
        all_detections,
        fps=fps,
        manual_anchor_frames=manual_frames,
        spec=IIHF_RINK,
    )

    # 3. Global 2D metric rink-space Hungarian tracklet stitching (with bench-change boundary guard!)
    all_detections = stitch_tracks_in_rink_space(
        all_detections,
        track_appearances,
        fps=fps,
        spec=IIHF_RINK,
        parent_map=parent_map,
    )

    # 4. Smooth Hermite cubic-spline interpolation across occlusion/stitched gaps + ghost pruning
    H_r2i_by_frame = {
        fh.frame_idx: fh.H_rink_to_img
        for fh in smoothed_homographies
        if fh.valid and fh.H_rink_to_img is not None
    }
    all_detections = interpolate_player_gaps(
        all_detections, fps=fps, spec=IIHF_RINK, H_r2i_by_frame=H_r2i_by_frame
    )
    all_detections = deduplicate_frame_detections(all_detections, post_interp=True)

    smooth_player_trajectories(
        all_detections,
        fps=fps,
        savgol_window=max(7, int(round(fps * 0.35)) | 1),
        spec=IIHF_RINK,
    )

    dets_by_frame: dict[int, list[TrackDetection]] = defaultdict(list)
    for d in all_detections:
        dets_by_frame[d.frame_idx].append(d)

    # Phase-1 Zero-Label Puck Detection (camera-warped 3-frame dark motion + YOLO1280, cached once per clip!)
    puck_cands_px: dict[int, list[dict[str, Any]]] | None = cache.get("puck_candidates_v1")
    if puck_cands_px is None and len(valid_frames) >= 10 and (out_dir / "source.mp4").exists():
        try:
            from pipeline.puck_detector import detect_puck_candidates_for_clip

            puck_cands_px = detect_puck_candidates_for_clip(
                out_dir / "source.mp4",
                smoothed_homographies,
                inter_M,
                player_boxes_by_frame,
                spec=IIHF_RINK,
            )
            cache["puck_candidates_v1"] = puck_cands_px
            cache_path = out_dir / CACHE_FILENAME
            if cache_path.exists():
                with cache_path.open("wb") as fp:
                    pickle.dump(cache, fp, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            puck_cands_px = None

    if puck_cands_px:
        # Project enhanced puck candidates through the current stabilized homographies
        fused_puck_obs: dict[int, list[PuckObservation]] = defaultdict(list)
        for f_idx, c_list in puck_cands_px.items():
            if f_idx >= actual_frames:
                continue
            fh = smoothed_homographies[f_idx]
            if not fh.valid or fh.H_img_to_rink is None:
                continue
            for c in c_list:
                bx1, by1, bx2, by2 = c["bbox"]
                px, py = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
                rx, ry = project_points(fh.H_img_to_rink, np.array([px, py]))
                fused_puck_obs[f_idx].append(
                    PuckObservation(
                        f_idx, float(rx), float(ry), float(c["conf"]), c["bbox"], source=str(c.get("source", "yolo1280"))
                    )
                )
        # Also include original raw_dets puck observations as backup if not already covered
        for f_idx, orig_list in puck_obs_by_frame.items():
            if not fused_puck_obs.get(f_idx):
                fused_puck_obs[f_idx].extend(orig_list)
        puck_obs_input = fused_puck_obs
    else:
        puck_obs_input = puck_obs_by_frame

    puck_traj = build_puck_trajectory(
        puck_obs_input,
        valid_frames,
        segment_by_frame,
        fps=fps,
        spec=IIHF_RINK,
        players_by_frame=dets_by_frame,
    )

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

    frames_json = []
    for f_idx in range(actual_frames):
        fh = smoothed_homographies[f_idx]
        hlth = health_list[f_idx]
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
            is_detected = bool(pk.bbox) and (not pk.interpolated) and (pk.mode != "goal")
            puck_out = {
                "x": round(pk.x_m, 2),
                "y": round(pk.y_m, 2),
                "conf": round(pk.conf, 2),
                "interpolated": pk.interpolated,
                "speed_kmh": round(pk.speed_kmh, 1),
                "mode": pk.mode,
                "carrier_id": pk.carrier_id,
                "bbox": [round(float(v), 1) for v in pk.bbox] if is_detected else None,
            }
        h_r2i_flat = (
            [round(float(v), 6) for v in fh.H_rink_to_img.ravel()]
            if (fh.valid and fh.H_rink_to_img is not None)
            else None
        )
        frames_json.append(
            {
                "frame": f_idx,
                "t": round(f_idx / fps, 3),
                "valid": fh.valid,
                "segment": fh.segment_id,
                "interpolated_h": fh.interpolated,
                "manual_anchor": f_idx in manual_frames,
                "reproj_err_px": round(fh.reproj_err_px, 1) if fh.reproj_err_px >= 0 else None,
                "H_r2i": h_r2i_flat,
                "health": {
                    "score": hlth.score,
                    "status": hlth.status,
                    "anomalies": hlth.anomalies,
                    "reasons": hlth.reasons,
                },
                "players": players_out,
                "puck": puck_out,
            }
        )

    solve_ms = round((time.time() - t0) * 1000.0, 1)
    payload = {
        "clip_id": out_dir.name,
        "source_name": cache.get("source_name", out_dir.name),
        "video_file": "source.mp4",
        "debug_video_file": "debug.mp4" if (out_dir / "debug.mp4").exists() else None,
        "has_cache": True,
        "arena_id": active_arena_id,
        "fps": round(fps, 6),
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
            "processing_time_s": processing_time_s if processing_time_s > 0 else round(solve_ms / 1000.0, 2),
            "recalibrate_ms": solve_ms,
            "health": health_summary,
            "manual_anchor_count": len(anchors),
        },
        "frames": frames_json,
    }

    tracks_path = out_dir / "tracks.json"
    tracks_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def recalibrate_clip(out_dir: Path) -> dict[str, Any]:
    """Load cached pipeline data and re-solve tracks.json in < 1 second using current anchors.json."""
    cache_path = out_dir / CACHE_FILENAME
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Clip '{out_dir.name}' was processed before caching was added. Re-run pipeline once to enable instant recalibration."
        )
    with cache_path.open("rb") as fp:
        cache = pickle.load(fp)
    return build_tracks_payload_from_cache(out_dir, cache)


def apply_arena_to_clip(out_dir: Path, arena_id: str | None, stride: int = 6) -> dict[str, Any]:
    """Run RootSIFT Arena Visual Memory localization on a cached clip (or clear arena if arena_id is None)."""
    from pipeline.arena_memory import load_arena_views, localize_video_against_arena

    cache_path = out_dir / CACHE_FILENAME
    if not cache_path.exists():
        raise FileNotFoundError(f"Clip '{out_dir.name}' has no cache.")
    with cache_path.open("rb") as fp:
        cache = pickle.load(fp)

    if not arena_id:
        cache.pop("arena_homographies", None)
        cache.pop("arena_id", None)
        with cache_path.open("wb") as fp:
            pickle.dump(cache, fp, protocol=pickle.HIGHEST_PROTOCOL)
        return build_tracks_payload_from_cache(out_dir, cache)

    views = load_arena_views(arena_id)
    if not views:
        raise ValueError(f"Arena '{arena_id}' has no saved reference views.")

    video_path = out_dir / "source.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Missing source.mp4 in {out_dir}")

    arena_homs = localize_video_against_arena(
        video_path,
        views,
        cache["player_boxes_by_frame"],
        cache["actual_frames"],
        stride=stride,
        arena_id=arena_id,
    )
    cache["arena_homographies"] = arena_homs
    cache["arena_id"] = arena_id
    with cache_path.open("wb") as fp:
        pickle.dump(cache, fp, protocol=pickle.HIGHEST_PROTOCOL)

    return build_tracks_payload_from_cache(
        out_dir, cache, arena_homographies=arena_homs, arena_id=arena_id
    )

"""Player/goaltender/referee tracking, DINOv2 + ice-masked team/referee classification,
2D rink-space global tracklet stitching (with bench-change boundary awareness), and Hermite smoothing.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from pipeline.rink_template import IIHF_RINK, RinkSpec, clamp_to_rink


@dataclass
class TrackDetection:
    frame_idx: int
    track_id: int
    role: str  # "player" | "goaltender" | "referee"
    bbox: list[float]  # [x1, y1, x2, y2]
    conf: float
    x_m: float
    y_m: float
    segment_id: int
    team: str = "unknown"  # "home" | "away" | "referee" | "unknown"
    speed_kmh: float = 0.0
    interpolated: bool = False


def extract_jersey_feature(frame_bgr: np.ndarray, bbox: list[float]) -> tuple[np.ndarray, np.ndarray] | None:
    """Fast fallback CIE Lab color feature + representative RGB from a player's jersey torso."""
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    if bw < 10 or bh < 18:
        return None

    tx1 = max(0, int(x1 + 0.24 * bw))
    tx2 = min(w_img, int(x2 - 0.24 * bw))
    ty1 = max(0, int(y1 + 0.20 * bh))
    ty2 = min(h_img, int(y1 + 0.54 * bh))
    if tx2 - tx1 < 4 or ty2 - ty1 < 4:
        return None

    crop_bgr = frame_bgr[ty1:ty2, tx1:tx2]
    crop_lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    pixels_lab = crop_lab.reshape(-1, 3)
    pixels_rgb = crop_rgb.reshape(-1, 3)

    med_lab = np.median(pixels_lab, axis=0)
    q25_lab = np.percentile(pixels_lab, 25, axis=0)
    q75_lab = np.percentile(pixels_lab, 75, axis=0)

    chroma = np.hypot(pixels_lab[:, 1] - 128.0, pixels_lab[:, 2] - 128.0)
    bright_white_frac = float(np.mean((pixels_lab[:, 0] > 165.0) & (chroma < 16.0)))
    med_chroma = float(np.median(chroma))

    feat = np.array(
        [
            med_lab[0] / 255.0 * 1.4,
            (med_lab[1] - 128.0) / 128.0 * 2.2,
            (med_lab[2] - 128.0) / 128.0 * 2.2,
            q25_lab[0] / 255.0 * 0.7,
            q75_lab[0] / 255.0 * 0.7,
            (q75_lab[1] - 128.0) / 128.0 * 1.0,
            (q75_lab[2] - 128.0) / 128.0 * 1.0,
            bright_white_frac * 1.6,
            med_chroma / 80.0 * 1.2,
        ],
        dtype=np.float32,
    )

    if med_chroma > 18.0:
        high_c = pixels_rgb[chroma >= np.percentile(chroma, 55)]
        rep_rgb = np.median(high_c, axis=0) if len(high_c) > 0 else np.median(pixels_rgb, axis=0)
    else:
        rep_rgb = np.median(pixels_rgb, axis=0)

    return feat, rep_rgb


def _rgb_to_hex(rgb: np.ndarray) -> str:
    r, g, b = [int(max(0, min(255, round(float(v))))) for v in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def _make_display_color(rgb: np.ndarray) -> str:
    """Adjust raw jersey RGB slightly so white jerseys stay crisp and dark/colored jerseys pop on ice."""
    r, g, b = [float(v) for v in rgb]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = max(r, g, b) - min(r, g, b)
    if (lum > 135 and sat < 38) or (lum > 105 and sat < 24):
        return "#f8fafc"  # Crisp white jersey under dim/arena lighting
    if lum < 70 and sat < 34:
        return "#1e293b"  # Crisp dark/navy/black jersey
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0].astype(np.float32)
    hsv[1] = min(255.0, max(135.0, hsv[1] * 1.45))
    hsv[2] = max(145.0, min(245.0, hsv[2] * 1.25))
    bgr_out = cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0]
    return _rgb_to_hex(np.array([bgr_out[2], bgr_out[1], bgr_out[0]]))


def _box_iou(a: list[float], b: list[float]) -> float:
    if len(a) != 4 or len(b) != 4:
        return 0.0
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ab - inter)


def deduplicate_frame_detections(
    detections: list[TrackDetection],
    *,
    post_interp: bool = False,
) -> list[TrackDetection]:
    """Remove duplicate boxes of the same person on the same frame:
    - Cross-class / same-class high-IoU NMS (>= 0.42)
    - Banner-sliced referees (TV score graphic splitting one zebra into top & bottom halves!)
    - Post-interpolation ghosts landing within 0.85m of a real detected player of the same role/team
    """
    by_frame: dict[int, list[TrackDetection]] = defaultdict(list)
    for d in detections:
        by_frame[d.frame_idx].append(d)

    out: list[TrackDetection] = []
    for f_idx in sorted(by_frame.keys()):
        dets = by_frame[f_idx]
        # Prefer real (non-interpolated) detections first, then higher confidence & taller boxes
        dets.sort(
            key=lambda d: (
                0 if not d.interpolated else 1,
                -d.conf,
                -((d.bbox[3] - d.bbox[1]) if len(d.bbox) == 4 else 0.0),
            )
        )
        kept: list[TrackDetection] = []
        for d in dets:
            dup = False
            for k in kept:
                # 1. Image-space overlapping boxes (same person detected twice across classes/tracks)
                if _box_iou(d.bbox, k.bbox) >= 0.42:
                    dup = True
                    break
                dist_m = float(np.hypot(d.x_m - k.x_m, d.y_m - k.y_m))
                # 2. Vertically sliced referee (TV lower-third banner splits one referee in half!)
                if d.role == "referee" and k.role == "referee":
                    if dist_m < 2.2:
                        dup = True
                        break
                    if len(d.bbox) == 4 and len(k.bbox) == 4:
                        cx_d = 0.5 * (d.bbox[0] + d.bbox[2])
                        cx_k = 0.5 * (k.bbox[0] + k.bbox[2])
                        v_gap = max(d.bbox[1] - k.bbox[3], k.bbox[1] - d.bbox[3])
                        if abs(cx_d - cx_k) < 55.0 and v_gap < 40.0:
                            dup = True
                            break
                # 3. Post-interpolation ghost sitting right on top of a real detection of same role/team
                if post_interp and d.interpolated and not k.interpolated:
                    if d.role == k.role and d.team == k.team and dist_m < 0.90:
                        dup = True
                        break
            if not dup:
                kept.append(d)
        out.extend(kept)
    return out


def split_teleported_tracks(
    detections: list[TrackDetection],
    fps: float,
    max_single_step_m: float = 3.6,
    max_bridge_speed_mps: float = 15.5,
) -> tuple[list[TrackDetection], dict[int, int]]:
    """Split any raw BoT-SORT track that makes an impossible 2D rink jump (ID swap during crossing).

    Returns (updated_detections, child_to_parent_tid) so split tracklets retain appearance metadata.
    """
    by_track_seg: dict[tuple[int, int], list[TrackDetection]] = defaultdict(list)
    for d in detections:
        by_track_seg[(d.track_id, d.segment_id)].append(d)

    next_tid = (max((d.track_id for d in detections), default=0) // 1000 + 1) * 1000 + 1
    parent_map: dict[int, int] = {}
    dt = 1.0 / max(fps, 1.0)

    for (tid, _), seq in by_track_seg.items():
        seq.sort(key=lambda item: item.frame_idx)
        cur_tid = tid
        parent_map[cur_tid] = tid
        for i in range(1, len(seq)):
            d0, d1 = seq[i - 1], seq[i]
            df = max(1, d1.frame_idx - d0.frame_idx)
            dist = float(np.hypot(d1.x_m - d0.x_m, d1.y_m - d0.y_m))
            allowed = max(max_single_step_m, max_bridge_speed_mps * df * dt + 1.2)
            if dist > allowed:
                cur_tid = next_tid
                next_tid += 1
                parent_map[cur_tid] = tid
            d1.track_id = cur_tid

    return detections, parent_map


def _is_in_goal_crease_zone(x_m: float, y_m: float, spec: RinkSpec) -> bool:
    """True if (x, y) lies tightly inside either goal crease (excludes skaters near faceoff dots!)."""
    cy = spec.width_m * 0.5
    in_y = abs(y_m - cy) <= 3.0
    near_left = x_m <= spec.goal_line_m + 2.8
    near_right = x_m >= (spec.length_m - spec.goal_line_m) - 2.8
    return in_y and (near_left or near_right)


def _is_in_bench_zone(x_m: float, y_m: float, spec: RinkSpec) -> bool:
    """True if (x, y) is along the player-bench board boundary (where line-change swaps happen!)."""
    # Standard IIHF player benches sit along the far boards (y ~ 0) across mid-rink [14.5m .. 45.5m].
    # Some smaller arenas place benches on near boards (y ~ 30), so allow near-boards mid-rink too.
    in_mid_x = 14.5 <= x_m <= (spec.length_m - 14.5)
    near_far_boards = y_m <= 2.3
    near_near_boards = y_m >= (spec.width_m - 2.3)
    return in_mid_x and (near_far_boards or near_near_boards)


def _estimate_tracklet_end_velocity(
    seq: list[TrackDetection], fps: float, *, at_start: bool
) -> tuple[float, float]:
    """Estimate smooth 2D skating velocity (m/s) at the start or end of a tracklet."""
    if len(seq) < 2:
        return (0.0, 0.0)
    win = min(len(seq), max(3, int(round(fps * 0.25))))
    sub = seq[:win] if at_start else seq[-win:]
    t = np.array([d.frame_idx / max(fps, 1.0) for d in sub], dtype=np.float64)
    dt = t[-1] - t[0]
    if dt < 1e-4:
        return (0.0, 0.0)
    t_c = t - t.mean()
    denom = float(np.dot(t_c, t_c))
    if denom < 1e-6:
        return (0.0, 0.0)
    xs = np.array([d.x_m for d in sub], dtype=np.float64)
    ys = np.array([d.y_m for d in sub], dtype=np.float64)
    vx = float(np.dot(t_c, xs - xs.mean()) / denom)
    vy = float(np.dot(t_c, ys - ys.mean()) / denom)
    # Clamp physical skating velocity (<= 11.5 m/s ~ 41 km/h)
    spd = float(np.hypot(vx, vy))
    if spd > 11.5:
        scale = 11.5 / spd
        vx *= scale
        vy *= scale
    return (vx, vy)


def classify_roles_and_teams(
    detections: list[TrackDetection],
    track_appearances: dict[int, dict[str, Any]] | None,
    track_jersey_samples: dict[int, list[tuple[np.ndarray, np.ndarray]]],
    fps: float,
    spec: RinkSpec = IIHF_RINK,
    parent_map: dict[int, int] | None = None,
) -> dict[str, dict[str, str]]:
    """Unified DINOv2 + ice-masked color role (Player/Goalie/Referee) and Home/Away team classifier.

    Fixes:
      - Unifies role per track (no player/referee flickering) + rescues missed refs & goalies
      - Ice-masked Lab/HSV color + PCA-compressed DINOv2 embeddings separate dark-vs-yellow, dark-vs-white,
        red-vs-white, and sponsor-covered European jerseys
      - Frame-count-weighted KMeans with outlier-collapse protection (prevents 94%/6% collapse!)
    """
    if not track_appearances:
        return classify_teams_whole_clip(detections, track_jersey_samples, spec=spec)

    def _app_for(tid: int) -> dict[str, Any] | None:
        if tid in track_appearances:
            return track_appearances[tid]
        if parent_map and parent_map.get(tid) in track_appearances:
            return track_appearances[parent_map[tid]]
        return None

    by_tid: dict[int, list[TrackDetection]] = defaultdict(list)
    for d in detections:
        by_tid[d.track_id].append(d)

    teams_meta = {
        "home": {"name": "Team A", "color": "#ef4444", "raw_color": "#ef4444"},
        "away": {"name": "Team B", "color": "#f8fafc", "raw_color": "#f8fafc"},
        "referee": {"name": "Referee", "color": "#facc15", "raw_color": "#facc15"},
    }

    if not by_tid:
        return teams_meta

    # --- Step 1: Per-track role unification (Goaltender & Referee anchors) ---
    track_role: dict[int, str] = {}
    yolo_ref_frac: dict[int, float] = {}
    yolo_goalie_frac: dict[int, float] = {}
    crease_frac: dict[int, float] = {}

    for tid, seq in by_tid.items():
        seq.sort(key=lambda item: item.frame_idx)
        n = len(seq)
        role_counts = Counter(d.role for d in seq)
        g_frac = role_counts.get("goaltender", 0) / n
        r_frac = role_counts.get("referee", 0) / n
        c_frac = sum(1 for d in seq if _is_in_goal_crease_zone(d.x_m, d.y_m, spec)) / n
        yolo_goalie_frac[tid] = g_frac
        yolo_ref_frac[tid] = r_frac
        crease_frac[tid] = c_frac

        # Estimate rough displacement speed to spot stationary goalies missed by YOLO
        if n >= 8:
            span_s = max(0.25, (seq[-1].frame_idx - seq[0].frame_idx) / max(fps, 1.0))
            net_disp = float(np.hypot(seq[-1].x_m - seq[0].x_m, seq[-1].y_m - seq[0].y_m))
            avg_spd_kmh = (net_disp / span_s) * 3.6
        else:
            avg_spd_kmh = 15.0

        if (g_frac >= 0.35 and c_frac >= 0.30) or (n >= 15 and c_frac >= 0.85 and avg_spd_kmh < 5.5 and r_frac < 0.15):
            track_role[tid] = "goaltender"
        elif r_frac >= 0.55 and c_frac < 0.35:
            track_role[tid] = "referee"
        else:
            track_role[tid] = "player"

    # Build confident Referee DINOv2 prototype (from tracks YOLO strongly tagged as referee)
    ref_proto_embs = []
    for tid, r in track_role.items():
        if r == "referee":
            app = _app_for(tid)
            if app is not None and "dinov2" in app:
                ref_proto_embs.append(app["dinov2"])
    ref_proto = None
    if ref_proto_embs:
        ref_proto = np.mean(np.stack(ref_proto_embs, axis=0), axis=0)
        nrm = float(np.linalg.norm(ref_proto))
        if nrm > 1e-8:
            ref_proto = ref_proto / nrm

    # Rescue missed referees ONLY when YOLO also gave referee evidence (avoids tagging white/dark
    # skaters with big black/white jersey numbers as referees!)
    for tid, r in list(track_role.items()):
        if r != "player" or crease_frac[tid] >= 0.35:
            continue
        if yolo_ref_frac[tid] < 0.22:
            continue
        app = _app_for(tid)
        if app is None:
            continue
        stripe = float(app.get("stripe_score", 0.0))
        orange = float(app.get("orange_band_cue", 0.0))
        neutral = float(app.get("neutral_frac", 0.0))
        ref_sim = float(np.dot(app["dinov2"], ref_proto)) if ref_proto is not None else 0.0

        if (
            (yolo_ref_frac[tid] >= 0.35 and (neutral >= 0.55 or orange >= 0.20 or ref_sim >= 0.65))
            or (yolo_ref_frac[tid] >= 0.22 and ref_sim >= 0.72 and stripe >= 0.25 and neutral >= 0.65)
        ):
            track_role[tid] = "referee"

    # --- Step 2: Balanced DINOv2 + Ice-Masked Color 2-Team Skater Clustering ---
    skater_tids = [tid for tid, r in sorted(track_role.items()) if r == "player" and _app_for(tid) is not None]
    if len(skater_tids) < 2:
        for d in detections:
            d.role = track_role.get(d.track_id, d.role)
            d.team = "referee" if d.role == "referee" else "home"
        return teams_meta

    dino_mat = np.stack([_app_for(tid)["dinov2"] for tid in skater_tids], axis=0)  # (N, 384)
    color_mat = np.stack([_app_for(tid)["color_vec"] for tid in skater_tids], axis=0)  # (N, 10)
    rgb_mat = np.stack([_app_for(tid)["rep_rgb"] for tid in skater_tids], axis=0)  # (N, 3)
    weights = np.array([np.sqrt(max(1, len(by_tid[tid]))) for tid in skater_tids], dtype=np.float64)
    frame_counts = np.array([len(by_tid[tid]) for tid in skater_tids], dtype=np.float64)

    # Compress DINOv2 via PCA to retain dominant jersey-style variance without noisy background dimensions
    if len(skater_tids) >= 6:
        n_comp = min(12, len(skater_tids) - 1, dino_mat.shape[1])
        dino_low = PCA(n_components=n_comp, random_state=42).fit_transform(dino_mat)
        # Scale DINOv2 block to match color block energy cleanly
        d_std = float(np.std(dino_low)) + 1e-6
        dino_scaled = (dino_low / d_std) * 0.90
    else:
        dino_scaled = dino_mat * 1.5

    c_std = float(np.std(color_mat)) + 1e-6
    color_scaled = (color_mat / c_std) * 1.35

    X = np.hstack([color_scaled, dino_scaled]).astype(np.float64)

    km2 = KMeans(n_clusters=2, n_init=30, random_state=42)
    labels = km2.fit_predict(X, sample_weight=weights)
    centers = km2.cluster_centers_

    # Outlier-collapse guard: in hockey, two teams on ice should NEVER be a 94% / 6% split!
    f0 = float(frame_counts[labels == 0].sum())
    f1 = float(frame_counts[labels == 1].sum())
    total_f = max(1.0, f0 + f1)
    if min(f0, f1) / total_f < 0.18 and len(skater_tids) >= 6:
        km3 = KMeans(n_clusters=3, n_init=30, random_state=42)
        lbl3 = km3.fit_predict(X, sample_weight=weights)
        c_frames = [(k, float(frame_counts[lbl3 == k].sum())) for k in range(3)]
        c_frames.sort(key=lambda item: item[1], reverse=True)
        top_a, top_b = c_frames[0][0], c_frames[1][0]
        centers = np.vstack([km3.cluster_centers_[top_a], km3.cluster_centers_[top_b]])
        # Assign every skater track to the closer of the two real team centroids
        d_to_a = np.linalg.norm(X - centers[0], axis=1)
        d_to_b = np.linalg.norm(X - centers[1], axis=1)
        labels = (d_to_b < d_to_a).astype(int)

    # Demote false-positive referees if their DINOv2+color is way closer to a team cluster than ref prototype
    # (and YOLO referee confidence wasn't overwhelming)
    team_dino_centers = []
    for c_idx in (0, 1):
        mask = labels == c_idx
        if np.any(mask):
            w_c = weights[mask][:, None]
            tc = (dino_mat[mask] * w_c).sum(axis=0)
            tc /= max(1e-8, float(np.linalg.norm(tc)))
            team_dino_centers.append(tc)
        else:
            team_dino_centers.append(np.zeros(dino_mat.shape[1], dtype=np.float32))

    # Deterministic team ordering: darker / more saturated jersey = 'home', lighter/white = 'away'
    def _weighted_rgb(mask: np.ndarray) -> np.ndarray:
        if not np.any(mask):
            return np.array([128.0, 128.0, 128.0])
        # Use weighted median-like robust mean on top tracks
        w_m = frame_counts[mask]
        return np.average(rgb_mat[mask], axis=0, weights=w_m)

    rgb0 = _weighted_rgb(labels == 0)
    rgb1 = _weighted_rgb(labels == 1)
    lum0 = 0.299 * rgb0[0] + 0.587 * rgb0[1] + 0.114 * rgb0[2]
    lum1 = 0.299 * rgb1[0] + 0.587 * rgb1[1] + 0.114 * rgb1[2]
    home_cluster = 0 if lum0 <= lum1 else 1
    away_cluster = 1 - home_cluster

    home_rgb = rgb0 if home_cluster == 0 else rgb1
    away_rgb = rgb1 if home_cluster == 0 else rgb0
    teams_meta["home"]["raw_color"] = _rgb_to_hex(home_rgb)
    teams_meta["home"]["color"] = _make_display_color(home_rgb)
    teams_meta["away"]["raw_color"] = _rgb_to_hex(away_rgb)
    teams_meta["away"]["color"] = _make_display_color(away_rgb)

    track_to_team: dict[int, str] = {}
    for tid, lbl in zip(skater_tids, labels):
        track_to_team[tid] = "home" if lbl == home_cluster else "away"

    # Assign any skater without DINOv2 appearance via fallback color
    home_color_c = np.average(color_mat[labels == home_cluster], axis=0, weights=weights[labels == home_cluster])
    away_color_c = np.average(color_mat[labels == away_cluster], axis=0, weights=weights[labels == away_cluster])
    home_dino_c = team_dino_centers[home_cluster]
    away_dino_c = team_dino_centers[away_cluster]

    # Assign goaltenders using combined DINOv2 + ice-masked color similarity
    for tid, r in track_role.items():
        if r == "referee":
            track_to_team[tid] = "referee"
        elif r == "goaltender":
            app = _app_for(tid)
            if app is not None:
                sim_h = float(np.dot(app["dinov2"], home_dino_c)) - 0.12 * float(
                    np.linalg.norm(app["color_vec"] - home_color_c)
                )
                sim_a = float(np.dot(app["dinov2"], away_dino_c)) - 0.12 * float(
                    np.linalg.norm(app["color_vec"] - away_color_c)
                )
                track_to_team[tid] = "home" if sim_h >= sim_a else "away"
            else:
                xs = [d.x_m for d in by_tid[tid]]
                track_to_team[tid] = "home" if (np.mean(xs) < spec.length_m * 0.5) else "away"
        elif tid not in track_to_team:
            track_to_team[tid] = "home"

    for d in detections:
        d.role = track_role.get(d.track_id, d.role)
        d.team = track_to_team.get(d.track_id, "referee" if d.role == "referee" else "home")

    return teams_meta


def classify_teams_whole_clip(
    detections: list[TrackDetection],
    track_jersey_samples: dict[int, list[tuple[np.ndarray, np.ndarray]]],
    spec: RinkSpec = IIHF_RINK,
) -> dict[str, dict[str, str]]:
    """Fallback CIE Lab K-Means team classifier when DINOv2 appearances are unavailable."""
    skater_ids = sorted(
        {d.track_id for d in detections if d.role == "player" and len(track_jersey_samples.get(d.track_id, [])) > 0}
    )

    teams_meta = {
        "home": {"name": "Team A", "color": "#ef4444", "raw_color": "#ef4444"},
        "away": {"name": "Team B", "color": "#f8fafc", "raw_color": "#f8fafc"},
        "referee": {"name": "Referee", "color": "#facc15", "raw_color": "#facc15"},
    }

    if len(skater_ids) < 2:
        for d in detections:
            d.team = "referee" if d.role == "referee" else "home"
        return teams_meta

    track_feats = []
    track_rgbs = []
    for tid in skater_ids:
        samples = track_jersey_samples[tid]
        feats = np.stack([s[0] for s in samples], axis=0)
        rgbs = np.stack([s[1] for s in samples], axis=0)
        track_feats.append(np.median(feats, axis=0))
        track_rgbs.append(np.median(rgbs, axis=0))

    X = np.stack(track_feats, axis=0)
    rgbs_arr = np.stack(track_rgbs, axis=0)

    km = KMeans(n_clusters=2, n_init=20, random_state=42)
    labels = km.fit_predict(X)

    c0_lum = float(np.mean(rgbs_arr[labels == 0]))
    c1_lum = float(np.mean(rgbs_arr[labels == 1]))
    home_cluster = 0 if c0_lum <= c1_lum else 1
    away_cluster = 1 - home_cluster

    home_rgb = np.median(rgbs_arr[labels == home_cluster], axis=0)
    away_rgb = np.median(rgbs_arr[labels == away_cluster], axis=0)

    teams_meta["home"]["raw_color"] = _rgb_to_hex(home_rgb)
    teams_meta["home"]["color"] = _make_display_color(home_rgb)
    teams_meta["away"]["raw_color"] = _rgb_to_hex(away_rgb)
    teams_meta["away"]["color"] = _make_display_color(away_rgb)

    track_to_team: dict[int, str] = {}
    for tid, lbl in zip(skater_ids, labels):
        track_to_team[tid] = "home" if lbl == home_cluster else "away"

    goalie_ids = sorted({d.track_id for d in detections if d.role == "goaltender"})
    for gid in goalie_ids:
        samples = track_jersey_samples.get(gid, [])
        if samples:
            g_feat = np.median(np.stack([s[0] for s in samples], axis=0), axis=0)
            d_home = float(np.linalg.norm(g_feat - km.cluster_centers_[home_cluster]))
            d_away = float(np.linalg.norm(g_feat - km.cluster_centers_[away_cluster]))
            track_to_team[gid] = "home" if d_home <= d_away else "away"
        else:
            xs = [d.x_m for d in detections if d.track_id == gid]
            track_to_team[gid] = "home" if (np.mean(xs) < spec.length_m / 2.0) else "away"

    for d in detections:
        if d.role == "referee":
            d.team = "referee"
        else:
            d.team = track_to_team.get(d.track_id, "home")

    return teams_meta


def stitch_tracks_in_rink_space(
    detections: list[TrackDetection],
    track_appearances: dict[int, dict[str, Any]] | None,
    fps: float,
    spec: RinkSpec = IIHF_RINK,
    parent_map: dict[int, int] | None = None,
    max_gap_s: float = 2.4,
    max_rounds: int = 4,
) -> list[TrackDetection]:
    """Globally stitch fragmented player tracklets in 2D metric rink coordinates via Hungarian matching.

    Features:
      - Constant-velocity kinematic prediction in rink meters (immune to fast broadcast camera pans!)
      - DINOv2 appearance similarity check (never stitches colliding opponents!)
      - Bench-board substitution guard: allows line-change teleports at the player benches without
        falsely stitching an outgoing player to an incoming substitute!
    """
    if not detections:
        return detections

    def _emb_for(tid: int) -> np.ndarray | None:
        if not track_appearances:
            return None
        app = track_appearances.get(tid)
        if app is None and parent_map:
            app = track_appearances.get(parent_map.get(tid, -1))
        return app.get("dinov2") if app is not None else None

    max_gap_frames = max(6, int(round(fps * max_gap_s)))
    dt_f = 1.0 / max(fps, 1.0)
    BIG = 1e6

    for _ in range(max_rounds):
        by_seg_tid: dict[tuple[int, int], list[TrackDetection]] = defaultdict(list)
        for d in detections:
            by_seg_tid[(d.segment_id, d.track_id)].append(d)

        # Process each calibrated shot segment independently
        segs = sorted({seg for seg, _ in by_seg_tid})
        merged_any = False

        for seg in segs:
            tids = sorted(tid for s, tid in by_seg_tid if s == seg)
            if len(tids) < 2:
                continue

            # Summarize each tracklet
            info = {}
            for tid in tids:
                seq = by_seg_tid[(seg, tid)]
                seq.sort(key=lambda item: item.frame_idx)
                v_start = _estimate_tracklet_end_velocity(seq, fps, at_start=True)
                v_end = _estimate_tracklet_end_velocity(seq, fps, at_start=False)
                info[tid] = {
                    "t0": seq[0].frame_idx,
                    "t1": seq[-1].frame_idx,
                    "p0": np.array([seq[0].x_m, seq[0].y_m], dtype=np.float64),
                    "p1": np.array([seq[-1].x_m, seq[-1].y_m], dtype=np.float64),
                    "v0": np.array(v_start, dtype=np.float64),
                    "v1": np.array(v_end, dtype=np.float64),
                    "role": seq[0].role,
                    "team": seq[0].team,
                    "emb": _emb_for(tid),
                    "len": len(seq),
                }

            n = len(tids)
            cost = np.full((n, n), BIG, dtype=np.float64)

            for i, ta in enumerate(tids):
                ia = info[ta]
                for j, tb in enumerate(tids):
                    if i == j:
                        continue
                    ib = info[tb]
                    gap = ib["t0"] - ia["t1"]
                    if gap < 1 or gap > max_gap_frames:
                        continue
                    if ia["role"] != ib["role"] or ia["team"] != ib["team"]:
                        continue

                    gap_s = gap * dt_f
                    # Bench-board substitution guard: if A disappears at the bench boards and B appears
                    # at the bench boards after >0.55s, treat as a legitimate line change (do NOT stitch!)
                    if (
                        gap_s > 0.55
                        and _is_in_bench_zone(ia["p1"][0], ia["p1"][1], spec)
                        and _is_in_bench_zone(ib["p0"][0], ib["p0"][1], spec)
                    ):
                        continue

                    straight_dist = float(np.linalg.norm(ib["p0"] - ia["p1"]))
                    max_spd = 4.8 if ia["role"] == "goaltender" else 11.5
                    # Goalie stays on the same half of the ice
                    if ia["role"] == "goaltender" and (ia["p1"][0] < 30.0) != (ib["p0"][0] < 30.0):
                        continue
                    if straight_dist > max(2.2, max_spd * gap_s + 1.4):
                        continue

                    # Symmetric constant-velocity prediction (damped over longer gaps so players don't overshoot)
                    damp = min(gap_s, 0.85)
                    pred_b = ia["p1"] + ia["v1"] * damp
                    pred_a = ib["p0"] - ib["v0"] * damp
                    kin_err = 0.5 * (
                        float(np.linalg.norm(ib["p0"] - pred_b)) + float(np.linalg.norm(ia["p1"] - pred_a))
                    )
                    max_kin = (1.6 + 2.4 * gap_s) if ia["role"] == "goaltender" else (2.4 + 3.8 * gap_s)
                    if kin_err > max_kin:
                        continue

                    # Appearance similarity gate (DINOv2)
                    app_pen = 0.0
                    if ia["emb"] is not None and ib["emb"] is not None:
                        cos_sim = float(np.dot(ia["emb"], ib["emb"]))
                        min_sim = 0.36 if ia["role"] != "player" else 0.44
                        if cos_sim < min_sim:
                            continue
                        app_pen = 3.2 * (1.0 - cos_sim)

                    c_val = kin_err + 0.35 * straight_dist + 0.35 * gap_s + app_pen
                    if c_val < 9.5:
                        cost[i, j] = c_val

            row_ind, col_ind = linear_sum_assignment(cost)
            # Apply non-conflicting merges (canonicalize chains via union-find)
            pairs = [(tids[r], tids[c]) for r, c in zip(row_ind, col_ind) if cost[r, c] < 9.5]
            if not pairs:
                continue

            remap: dict[int, int] = {}
            for ta, tb in pairs:
                root_a = ta
                while root_a in remap:
                    root_a = remap[root_a]
                remap[tb] = root_a

            for d in detections:
                if d.segment_id == seg and d.track_id in remap:
                    root = d.track_id
                    while root in remap:
                        root = remap[root]
                    d.track_id = root
            merged_any = True

        if not merged_any:
            break

    return detections


def interpolate_player_gaps(
    detections: list[TrackDetection],
    fps: float,
    max_gap_s: float = 2.2,
    min_track_frames: int = 4,
    max_bridge_speed_mps: float = 12.0,
    spec: RinkSpec = IIHF_RINK,
    H_r2i_by_frame: dict[int, np.ndarray] | None = None,
) -> list[TrackDetection]:
    """Bridge occlusion & stitched gaps using smooth cubic Hermite splines in 2D rink meters,
    and drop brief 1-3 frame ghost false positives.
    """
    by_track_seg: dict[tuple[int, int], list[TrackDetection]] = defaultdict(list)
    for d in detections:
        by_track_seg[(d.track_id, d.segment_id)].append(d)

    max_gap_frames = max(4, int(round(fps * max_gap_s)))
    dt = 1.0 / max(fps, 1.0)
    out: list[TrackDetection] = []

    for (_, _), seq in by_track_seg.items():
        seq.sort(key=lambda item: item.frame_idx)
        if len(seq) < min_track_frames:
            continue

        # Deduplicate same frame_idx (keep highest confidence)
        dedup: list[TrackDetection] = []
        for item in seq:
            if dedup and dedup[-1].frame_idx == item.frame_idx:
                if item.conf > dedup[-1].conf:
                    dedup[-1] = item
            else:
                dedup.append(item)

        for i, d0 in enumerate(dedup):
            out.append(d0)
            if i + 1 >= len(dedup):
                continue
            d1 = dedup[i + 1]
            gap = d1.frame_idx - d0.frame_idx
            if 1 < gap <= max_gap_frames:
                gap_s = gap * dt
                dist = float(np.hypot(d1.x_m - d0.x_m, d1.y_m - d0.y_m))
                if dist <= max(2.2, max_bridge_speed_mps * gap_s + 1.0):
                    # Estimate local entry/exit velocities for smooth Hermite curved skating arcs!
                    left_slice = dedup[max(0, i - 5) : i + 1]
                    right_slice = dedup[i + 1 : min(len(dedup), i + 7)]
                    v0 = np.array(_estimate_tracklet_end_velocity(left_slice, fps, at_start=False), dtype=np.float64)
                    v1 = np.array(_estimate_tracklet_end_velocity(right_slice, fps, at_start=True), dtype=np.float64)
                    # Damp tangents gently so Hermite curve never overshoots on long gaps
                    damp = 0.65 if gap_s > 0.6 else 0.85
                    m0 = v0 * gap_s * damp
                    m1 = v1 * gap_s * damp
                    p0 = np.array([d0.x_m, d0.y_m], dtype=np.float64)
                    p1 = np.array([d1.x_m, d1.y_m], dtype=np.float64)

                    for mid_f in range(d0.frame_idx + 1, d1.frame_idx):
                        u = (mid_f - d0.frame_idx) / gap
                        u2 = u * u
                        u3 = u2 * u
                        h00 = 2 * u3 - 3 * u2 + 1
                        h10 = u3 - 2 * u2 + u
                        h01 = -2 * u3 + 3 * u2
                        h11 = u3 - u2
                        pm = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
                        cx, cy = clamp_to_rink(float(pm[0]), float(pm[1]), spec)
                        # Reproject interpolated 2D rink position back through the current frame's homography
                        # so video boxes stay glued to the player even when the camera pans fast!
                        mid_bbox: list[float] = []
                        if H_r2i_by_frame is not None and mid_f in H_r2i_by_frame:
                            H_cur = H_r2i_by_frame[mid_f]
                            q = H_cur @ np.array([cx, cy, 1.0], dtype=np.float64)
                            if abs(q[2]) > 1e-6 and q[2] > 0:
                                sx, sy = float(q[0] / q[2]), float(q[1] / q[2])
                                w0, h0 = d0.bbox[2] - d0.bbox[0], d0.bbox[3] - d0.bbox[1]
                                w1, h1 = d1.bbox[2] - d1.bbox[0], d1.bbox[3] - d1.bbox[1]
                                bw = w0 + (w1 - w0) * u
                                bh = h0 + (h1 - h0) * u
                                mid_bbox = [sx - bw * 0.5, sy - bh * 0.97, sx + bw * 0.5, sy + bh * 0.03]
                        else:
                            mid_bbox = [d0.bbox[k] + (d1.bbox[k] - d0.bbox[k]) * u for k in range(4)]
                        out.append(
                            TrackDetection(
                                frame_idx=mid_f,
                                track_id=d0.track_id,
                                role=d0.role,
                                bbox=mid_bbox,
                                conf=min(d0.conf, d1.conf) * 0.65,
                                x_m=cx,
                                y_m=cy,
                                segment_id=d0.segment_id,
                                team=d0.team,
                                interpolated=True,
                            )
                        )
    return out


def smooth_player_trajectories(
    detections: list[TrackDetection],
    fps: float,
    savgol_window: int = 9,
    max_speed_kmh: float = 46.0,
    spec: RinkSpec = IIHF_RINK,
) -> None:
    """Apply offline per-track Savitzky-Golay smoothing in 2D rink meters and compute skating speed."""
    by_track_seg: dict[tuple[int, int], list[TrackDetection]] = defaultdict(list)
    for d in detections:
        by_track_seg[(d.track_id, d.segment_id)].append(d)

    dt_frame = 1.0 / max(fps, 1.0)

    for (_, _), seq in by_track_seg.items():
        seq.sort(key=lambda item: item.frame_idx)
        n = len(seq)
        if n == 0:
            continue

        xs = np.array([clamp_to_rink(d.x_m, d.y_m, spec)[0] for d in seq], dtype=np.float64)
        ys = np.array([clamp_to_rink(d.x_m, d.y_m, spec)[1] for d in seq], dtype=np.float64)

        win = min(savgol_window, n if n % 2 == 1 else n - 1)
        if win >= 5:
            xs = savgol_filter(xs, win, 2)
            ys = savgol_filter(ys, win, 2)

        for i, d in enumerate(seq):
            cx, cy = clamp_to_rink(float(xs[i]), float(ys[i]), spec)
            d.x_m = cx
            d.y_m = cy

        stride = max(1, int(round(fps * 0.15)))
        for i, d in enumerate(seq):
            j0 = max(0, i - stride)
            j1 = min(n - 1, i + stride)
            if j1 > j0:
                df = seq[j1].frame_idx - seq[j0].frame_idx
                if 0 < df <= int(fps * 0.8):
                    dist = np.hypot(seq[j1].x_m - seq[j0].x_m, seq[j1].y_m - seq[j0].y_m)
                    spd = (dist / (df * dt_frame)) * 3.6
                    d.speed_kmh = float(min(spd, max_speed_kmh))

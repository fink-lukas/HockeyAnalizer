"""Player/goaltender/referee tracking, whole-clip jersey team clustering, and 2D trajectory smoothing."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.signal import savgol_filter
from sklearn.cluster import KMeans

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


def extract_jersey_feature(frame_bgr: np.ndarray, bbox: list[float]) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract a lighting-robust CIE Lab color feature + representative RGB from a player's jersey torso."""
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    if bw < 10 or bh < 18:
        return None

    # Torso region: skips helmet (top ~20%), gloves/stick edges, and pants/skates (bottom ~45%)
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

    # Compute rich Lab summary: median + quartiles + chroma magnitude
    # Note: we intentionally keep white pixels because one hockey team almost always wears white jerseys!
    med_lab = np.median(pixels_lab, axis=0)
    q25_lab = np.percentile(pixels_lab, 25, axis=0)
    q75_lab = np.percentile(pixels_lab, 75, axis=0)

    # Chroma relative to neutral gray (128, 128 in OpenCV 8-bit Lab)
    chroma = np.hypot(pixels_lab[:, 1] - 128.0, pixels_lab[:, 2] - 128.0)
    bright_white_frac = float(np.mean((pixels_lab[:, 0] > 165.0) & (chroma < 16.0)))
    med_chroma = float(np.median(chroma))

    # Feature vector weighted for jersey separation (lightness + a/b hue + white ratio)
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

    # Representative visual RGB color (median of dominant saturation pixels if chromatic, else median RGB)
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
    """Adjust raw jersey RGB slightly so white jerseys stay crisp and dark jerseys stay readable on ice."""
    r, g, b = [float(v) for v in rgb]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = max(r, g, b) - min(r, g, b)
    if lum > 138 and sat < 38:
        return "#f8fafc"  # Crisp white jersey under dim/arena lighting
    if lum < 65 and sat < 30:
        return "#1e293b"  # Crisp dark/black jersey
    # Boost visibility for colored jerseys
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0].astype(np.float32)
    hsv[1] = min(255.0, max(130.0, hsv[1] * 1.45))
    hsv[2] = max(145.0, min(245.0, hsv[2] * 1.25))
    bgr_out = cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0]
    return _rgb_to_hex(np.array([bgr_out[2], bgr_out[1], bgr_out[0]]))


def classify_teams_whole_clip(
    detections: list[TrackDetection],
    track_jersey_samples: dict[int, list[tuple[np.ndarray, np.ndarray]]],
    spec: RinkSpec = IIHF_RINK,
) -> dict[str, dict[str, str]]:
    """Cluster all player tracks across the entire clip into 'home' and 'away' teams.

    Assigns a single consistent team per track_id so players never flicker mid-shift.
    Returns team metadata (display hex colors and raw RGB).
    """
    # Compute per-track median jersey feature for skaters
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

    # Order clusters deterministically: darker / more colorful jersey = 'home', lighter/white = 'away'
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

    # Assign goaltenders using jersey feature similarity to the 2 centroids (fallback to end-zone side)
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


def interpolate_player_gaps(
    detections: list[TrackDetection],
    fps: float,
    max_gap_s: float = 0.55,
    min_track_frames: int = 4,
    max_bridge_speed_mps: float = 13.0,
) -> list[TrackDetection]:
    """Bridge short occlusion gaps (< 0.55s) within each track and drop tiny 1-3 frame ghost false positives."""
    by_track_seg: dict[tuple[int, int], list[TrackDetection]] = defaultdict(list)
    for d in detections:
        by_track_seg[(d.track_id, d.segment_id)].append(d)

    max_gap_frames = max(3, int(round(fps * max_gap_s)))
    dt = 1.0 / max(fps, 1.0)
    out: list[TrackDetection] = []

    for (_, _), seq in by_track_seg.items():
        seq.sort(key=lambda item: item.frame_idx)
        # Drop brief 1-3 frame ghost detections (usually ad/crowd false positives)
        if len(seq) < min_track_frames:
            continue

        # Deduplicate same frame_idx if any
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
                dist = float(np.hypot(d1.x_m - d0.x_m, d1.y_m - d0.y_m))
                if dist <= max(1.8, max_bridge_speed_mps * gap * dt):
                    for mid_f in range(d0.frame_idx + 1, d1.frame_idx):
                        alpha = (mid_f - d0.frame_idx) / gap
                        mid_bbox = [
                            d0.bbox[k] + (d1.bbox[k] - d0.bbox[k]) * alpha for k in range(4)
                        ]
                        out.append(
                            TrackDetection(
                                frame_idx=mid_f,
                                track_id=d0.track_id,
                                role=d0.role,
                                bbox=mid_bbox,
                                conf=min(d0.conf, d1.conf) * 0.7,
                                x_m=d0.x_m + (d1.x_m - d0.x_m) * alpha,
                                y_m=d0.y_m + (d1.y_m - d0.y_m) * alpha,
                                segment_id=d0.segment_id,
                                team=d0.team,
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

        # Clamp slight board overhang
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

        # Compute instantaneous skating speed over a ~0.2s stride for stability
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

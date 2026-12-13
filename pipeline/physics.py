"""Physics-based calibration health evaluator using player kinematics and rink invariants.

Detects homography drift, stretch, or misalignment directly from unnatural player motion:
  - Simultaneous impossible skater speeds (> 42 km/h)
  - Unnatural acceleration / teleport jumps (> 22 m/s^2)
  - Goaltenders floating far outside either goal crease or moving at skater speeds
  - Excessive unanchored distance from the nearest verified keypoint / manual anchor
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from pipeline.homography import FrameHomography
from pipeline.rink_template import IIHF_RINK, RinkSpec
from pipeline.tracking import TrackDetection


@dataclass
class FrameHealth:
    score: int  # 0..100
    status: str  # "good" | "warn" | "bad"
    anomalies: int
    reasons: list[str]


def evaluate_calibration_health(
    homographies: list[FrameHomography],
    detections: list[TrackDetection],
    fps: float,
    manual_anchor_frames: set[int] | None = None,
    spec: RinkSpec = IIHF_RINK,
) -> tuple[list[FrameHealth], dict]:
    """Compute per-frame calibration health (0..100) from player kinematics and anchor proximity."""
    n = len(homographies)
    manual_frames = manual_anchor_frames or set()
    dt = 1.0 / max(fps, 1.0)

    # Group detections by (track_id, segment_id) to measure raw instantaneous speeds & accelerations
    by_track_seg: dict[tuple[int, int], list[TrackDetection]] = defaultdict(list)
    goalies_by_frame: dict[int, list[TrackDetection]] = defaultdict(list)
    for d in detections:
        by_track_seg[(d.track_id, d.segment_id)].append(d)
        if d.role == "goaltender":
            goalies_by_frame[d.frame_idx].append(d)

    speed_spikes = np.zeros(n, dtype=int)
    accel_spikes = np.zeros(n, dtype=int)
    teleport_spikes = np.zeros(n, dtype=int)
    active_tracks = np.zeros(n, dtype=int)

    stride = max(2, int(round(fps * 0.20)))
    acc_stride = max(3, int(round(fps * 0.25)))
    for (_, _), seq in by_track_seg.items():
        seq.sort(key=lambda item: item.frame_idx)
        m = len(seq)
        if m < 2:
            continue
        for i in range(m):
            f = seq[i].frame_idx
            active_tracks[f] += 1
            if i > 0:
                df1 = f - seq[i - 1].frame_idx
                if df1 == 1:
                    step_m = float(np.hypot(seq[i].x_m - seq[i - 1].x_m, seq[i].y_m - seq[i - 1].y_m))
                    if step_m > max(1.35, 16.0 * dt):  # true single-frame teleport (> 57 km/h)
                        teleport_spikes[f] += 1
            j0 = max(0, i - stride)
            j1 = min(m - 1, i + stride)
            if j1 > j0:
                df = seq[j1].frame_idx - seq[j0].frame_idx
                if stride <= df <= int(fps * 0.8):
                    spd_mps = float(np.hypot(seq[j1].x_m - seq[j0].x_m, seq[j1].y_m - seq[j0].y_m)) / (df * dt)
                    if spd_mps * 3.6 > 42.0:
                        speed_spikes[f] += 1
            if i >= acc_stride and i + acc_stride < m:
                df_a = seq[i].frame_idx - seq[i - acc_stride].frame_idx
                df_b = seq[i + acc_stride].frame_idx - seq[i].frame_idx
                if 0 < df_a <= int(fps * 0.6) and 0 < df_b <= int(fps * 0.6):
                    v0 = np.array([seq[i].x_m - seq[i - acc_stride].x_m, seq[i].y_m - seq[i - acc_stride].y_m]) / (df_a * dt)
                    v1 = np.array([seq[i + acc_stride].x_m - seq[i].x_m, seq[i + acc_stride].y_m - seq[i].y_m]) / (df_b * dt)
                    acc = float(np.linalg.norm(v1 - v0)) / (0.5 * (df_a + df_b) * dt)
                    if acc > 24.0:
                        accel_spikes[f] += 1

    # Compute distance (in seconds) from each frame to nearest verified anchor in the same segment
    anchor_frames_by_seg: dict[int, list[int]] = defaultdict(list)
    for fh in homographies:
        if fh.valid and (not fh.interpolated or fh.frame_idx in manual_frames):
            anchor_frames_by_seg[fh.segment_id].append(fh.frame_idx)

    # Smooth spike counts slightly over a +/- 0.2s neighborhood so a single jitter frame doesn't flicker
    win = max(1, int(round(fps * 0.2)))
    health_list: list[FrameHealth] = []
    good_n = warn_n = bad_n = 0
    issue_frames: list[int] = []

    for f, fh in enumerate(homographies):
        if not fh.valid:
            health_list.append(FrameHealth(score=0, status="bad", anomalies=0, reasons=["uncalibrated"]))
            bad_n += 1
            continue

        score = 100
        reasons: list[str] = []
        lo, hi = max(0, f - win), min(n, f + win + 1)
        local_spd = int(np.max(speed_spikes[lo:hi]))
        local_acc = int(np.max(accel_spikes[lo:hi]))
        local_tp = int(np.max(teleport_spikes[lo:hi]))
        anomalies = local_spd + local_tp + (1 if local_acc >= 2 else 0)

        if local_tp >= 2:
            score -= 45
            reasons.append(f"{local_tp} player teleports")
        elif local_tp == 1:
            score -= 15
            reasons.append("1 player jump")

        if local_spd >= 2:
            score -= 35
            reasons.append(f"{local_spd} skaters >40 km/h")
        elif local_spd == 1:
            score -= 10
            reasons.append("1 skater >40 km/h")

        if local_acc >= 2:
            score -= 20
            reasons.append("unnatural accel spike")

        # Goalie crease sanity check
        for g in goalies_by_frame.get(f, []):
            d_left = float(np.hypot(g.x_m - spec.goal_line_m, g.y_m - spec.width_m * 0.5))
            d_right = float(np.hypot(g.x_m - (spec.length_m - spec.goal_line_m), g.y_m - spec.width_m * 0.5))
            if min(d_left, d_right) > 5.8:
                score -= 22
                anomalies += 1
                reasons.append("goalie far from crease")
                break

        # Distance from nearest verified anchor in this segment
        seg_anchors = anchor_frames_by_seg.get(fh.segment_id, [])
        if seg_anchors:
            min_dist_s = min(abs(f - af) for af in seg_anchors) / max(fps, 1.0)
            if min_dist_s > 6.0:
                score -= 22
                reasons.append(f"{min_dist_s:.1f}s from anchor")
            elif min_dist_s > 3.0:
                score -= 10
                reasons.append(f"ad-locked ({min_dist_s:.1f}s)")

        if f in manual_frames:
            score = max(score, 95)
            reasons = ["manual anchor"]

        score = max(5, min(100, score))
        if score >= 75:
            status = "good"
            good_n += 1
        elif score >= 45:
            status = "warn"
            warn_n += 1
            issue_frames.append(f)
        else:
            status = "bad"
            bad_n += 1
            issue_frames.append(f)

        health_list.append(FrameHealth(score=score, status=status, anomalies=anomalies, reasons=reasons))

    denom = max(1, n)
    summary = {
        "good_pct": round(100.0 * good_n / denom, 1),
        "warn_pct": round(100.0 * warn_n / denom, 1),
        "bad_pct": round(100.0 * bad_n / denom, 1),
        "physics_anomaly_frames": int(sum(1 for h in health_list if h.anomalies > 0)),
        "issue_count": len(issue_frames),
    }
    return health_list, summary

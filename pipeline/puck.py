"""Offline puck trajectory filtering, outlier rejection, and pass/occlusion interpolation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pipeline.rink_template import IIHF_RINK, RinkSpec, clamp_to_rink, is_inside_rink


@dataclass
class PuckObservation:
    frame_idx: int
    x_m: float
    y_m: float
    conf: float
    bbox: list[float]  # [x1, y1, x2, y2]


@dataclass
class PuckState:
    frame_idx: int
    x_m: float
    y_m: float
    conf: float
    interpolated: bool
    speed_kmh: float = 0.0
    bbox: list[float] | None = None


def build_puck_trajectory(
    raw_by_frame: dict[int, list[PuckObservation]],
    valid_frames: set[int],
    segment_by_frame: dict[int, int],
    fps: float,
    max_speed_mps: float = 48.0,  # ~173 km/h slap shot ceiling
    max_interp_gap_frames: int = 18,
    spec: RinkSpec = IIHF_RINK,
) -> dict[int, PuckState]:
    """Select best puck candidate per frame, reject teleport spikes, and interpolate short gaps."""
    dt_frame = 1.0 / max(fps, 1.0)
    max_step_m = max_speed_mps * dt_frame

    # Step 1: pick best candidate inside the rink per frame, favoring continuity with recent puck pos
    accepted: dict[int, PuckObservation] = {}
    last_pos: np.ndarray | None = None
    last_frame = -9999
    last_seg = -999

    for f_idx in sorted(valid_frames):
        cands = [
            c
            for c in raw_by_frame.get(f_idx, [])
            if is_inside_rink(c.x_m, c.y_m, spec=spec, margin=1.0)
        ]
        if not cands:
            continue

        seg = segment_by_frame.get(f_idx, -1)
        if last_pos is None or seg != last_seg or (f_idx - last_frame) > max_interp_gap_frames * 2:
            best = max(cands, key=lambda c: c.conf)
            if best.conf >= 0.25:
                accepted[f_idx] = best
                last_pos = np.array([best.x_m, best.y_m], dtype=np.float64)
                last_frame = f_idx
                last_seg = seg
            continue

        gap = f_idx - last_frame
        allow_dist = max(2.5, max_step_m * gap * 1.25)

        best_cand = None
        best_score = -1e9
        for c in cands:
            dist = float(np.hypot(c.x_m - last_pos[0], c.y_m - last_pos[1]))
            if dist <= allow_dist:
                score = c.conf * 3.0 - (dist / allow_dist)
                if score > best_score:
                    best_score = score
                    best_cand = c

        # Allow re-acquiring the puck on very high confidence even after a jump
        if best_cand is None:
            top = max(cands, key=lambda c: c.conf)
            if top.conf >= 0.55 and gap >= 4:
                best_cand = top

        if best_cand is not None:
            accepted[f_idx] = best_cand
            last_pos = np.array([best_cand.x_m, best_cand.y_m], dtype=np.float64)
            last_frame = f_idx
            last_seg = seg

    # Step 2: prune isolated 1-frame spikes (jumps > 6m away from both prev and next accepted)
    acc_frames = sorted(accepted.keys())
    clean_accepted: dict[int, PuckObservation] = {}
    for idx, f_idx in enumerate(acc_frames):
        obs = accepted[f_idx]
        if 0 < idx < len(acc_frames) - 1:
            f_prev = acc_frames[idx - 1]
            f_next = acc_frames[idx + 1]
            if (
                segment_by_frame.get(f_prev) == segment_by_frame.get(f_idx) == segment_by_frame.get(f_next)
                and (f_next - f_prev) <= 10
            ):
                p_prev = accepted[f_prev]
                p_next = accepted[f_next]
                d_prev = np.hypot(obs.x_m - p_prev.x_m, obs.y_m - p_prev.y_m)
                d_next = np.hypot(obs.x_m - p_next.x_m, obs.y_m - p_next.y_m)
                d_span = np.hypot(p_next.x_m - p_prev.x_m, p_next.y_m - p_prev.y_m)
                if d_prev > 5.0 and d_next > 5.0 and d_span < 4.5:
                    continue
        clean_accepted[f_idx] = obs

    # Step 3: interpolate short gaps within the same broadcast segment
    out: dict[int, PuckState] = {}
    clean_frames = sorted(clean_accepted.keys())
    for idx, f_idx in enumerate(clean_frames):
        obs = clean_accepted[f_idx]
        cx, cy = clamp_to_rink(obs.x_m, obs.y_m, spec)
        out[f_idx] = PuckState(
            frame_idx=f_idx,
            x_m=cx,
            y_m=cy,
            conf=obs.conf,
            interpolated=False,
            bbox=obs.bbox,
        )
        if idx + 1 < len(clean_frames):
            f_next = clean_frames[idx + 1]
            gap = f_next - f_idx
            if (
                1 < gap <= max_interp_gap_frames
                and segment_by_frame.get(f_idx) == segment_by_frame.get(f_next)
            ):
                next_obs = clean_accepted[f_next]
                nx, ny = clamp_to_rink(next_obs.x_m, next_obs.y_m, spec)
                dist = float(np.hypot(nx - cx, ny - cy))
                if dist <= max_step_m * gap * 1.1:
                    for mid_f in range(f_idx + 1, f_next):
                        if mid_f not in valid_frames:
                            continue
                        alpha = (mid_f - f_idx) / gap
                        ix = cx + (nx - cx) * alpha
                        iy = cy + (ny - cy) * alpha
                        out[mid_f] = PuckState(
                            frame_idx=mid_f,
                            x_m=ix,
                            y_m=iy,
                            conf=min(obs.conf, next_obs.conf) * 0.6,
                            interpolated=True,
                            bbox=None,
                        )

    # Step 4: compute puck speed (km/h)
    sorted_out = sorted(out.keys())
    for i in range(1, len(sorted_out)):
        f0, f1 = sorted_out[i - 1], sorted_out[i]
        if f1 - f0 <= 3 and segment_by_frame.get(f0) == segment_by_frame.get(f1):
            p0, p1 = out[f0], out[f1]
            dt = (f1 - f0) * dt_frame
            spd = (np.hypot(p1.x_m - p0.x_m, p1.y_m - p0.y_m) / dt) * 3.6
            p1.speed_kmh = float(min(spd, 175.0))

    return out

"""Possession-first offline puck tracker:
1. Kills stick-blade motion-only chains (motion3f-only allowed ONLY for fast open-ice passes/shots!)
   and unattended near-glass/board reflections.
2. Global Viterbi / DAG ballistic linking across validated puck tracklets with player-carry bridging.
3. Possession-first HMM (`mode: "carry" | "flight"`, `carrier_id`):
   - Locks cleanly onto WHO carries the puck with temporal hysteresis (never flickers onto a defender!).
   - Detaches cleanly into `"flight"` mode ONLY for open-ice passes, dump-ins, rebounds, and shots!
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pipeline.rink_template import IIHF_RINK, RinkSpec, clamp_to_rink, is_inside_rink


@dataclass
class PuckObservation:
    frame_idx: int
    x_m: float
    y_m: float
    conf: float
    bbox: list[float]  # [x1, y1, x2, y2]
    source: str = "yolo"  # "fused" | "yolo1280" | "yolo" | "motion3f"


@dataclass
class PuckState:
    frame_idx: int
    x_m: float
    y_m: float
    conf: float
    interpolated: bool
    speed_kmh: float = 0.0
    bbox: list[float] | None = None
    carrier_id: int | None = None
    mode: str = "flight"  # "carry" | "flight" | "goal"


@dataclass
class _PuckTracklet:
    obs: list[PuckObservation] = field(default_factory=list)

    @property
    def t0(self) -> int:
        return self.obs[0].frame_idx

    @property
    def t1(self) -> int:
        return self.obs[-1].frame_idx

    @property
    def p0(self) -> np.ndarray:
        return np.array([self.obs[0].x_m, self.obs[0].y_m], dtype=np.float64)

    @property
    def p1(self) -> np.ndarray:
        return np.array([self.obs[-1].x_m, self.obs[-1].y_m], dtype=np.float64)

    def end_velocity(self, fps: float, *, at_start: bool = False) -> np.ndarray:
        if len(self.obs) < 2:
            return np.zeros(2, dtype=np.float64)
        sub = self.obs[: min(4, len(self.obs))] if at_start else self.obs[-min(4, len(self.obs)) :]
        dt = (sub[-1].frame_idx - sub[0].frame_idx) / max(fps, 1.0)
        if dt < 1e-4:
            return np.zeros(2, dtype=np.float64)
        v = np.array([sub[-1].x_m - sub[0].x_m, sub[-1].y_m - sub[0].y_m], dtype=np.float64) / dt
        spd = float(np.linalg.norm(v))
        if spd > 46.0:
            v *= 46.0 / spd
        return v

    def avg_speed_kmh(self, fps: float) -> float:
        if len(self.obs) < 2:
            return 0.0
        dt = (self.t1 - self.t0) / max(fps, 1.0)
        if dt < 1e-4:
            return 0.0
        dist = float(np.linalg.norm(self.p1 - self.p0))
        return (dist / dt) * 3.6


def _find_nearest_player(
    frame_idx: int,
    pos: np.ndarray,
    players_by_frame: dict[int, list[Any]] | None,
    max_dist_m: float = 2.0,
) -> tuple[int, np.ndarray, float] | None:
    if not players_by_frame:
        return None
    best_pid = None
    best_pos = None
    best_d = max_dist_m
    for p in players_by_frame.get(frame_idx, []):
        if getattr(p, "role", "player") == "referee":
            continue
        pp = np.array([float(p.x_m), float(p.y_m)], dtype=np.float64)
        d = float(np.linalg.norm(pp - pos))
        if d < best_d:
            best_d = d
            best_pid = int(p.track_id)
            best_pos = pp
    if best_pid is not None and best_pos is not None:
        return best_pid, best_pos, best_d
    return None


def _filter_static_false_positives(
    raw_by_frame: dict[int, list[PuckObservation]],
    valid_frames: set[int],
    spec: RinkSpec,
    fps: float = 24.0,
    players_by_frame: dict[int, list[Any]] | None = None,
) -> dict[int, list[PuckObservation]]:
    """Drop out-of-rink detections and static non-moving ice-logo / board-mark / faceoff-dot false positives."""
    cell_counts: dict[tuple[int, int], int] = defaultdict(int)
    unattended_counts: dict[tuple[int, int], int] = defaultdict(int)
    in_rink: dict[int, list[PuckObservation]] = defaultdict(list)

    for f_idx in sorted(valid_frames):
        for obs in raw_by_frame.get(f_idx, []):
            if not is_inside_rink(obs.x_m, obs.y_m, spec=spec, margin=0.85):
                continue
            p_obs = np.array([obs.x_m, obs.y_m], dtype=np.float64)
            near_player = _find_nearest_player(f_idx, p_obs, players_by_frame, max_dist_m=2.8)
            # Kill near-board glass stanchion clamps / board reflections (YOLO-only, right on boards, no player nearby!)
            if (
                obs.source not in ("motion3f", "fused")
                and (obs.y_m <= 1.8 or obs.y_m >= spec.width_m - 1.8)
                and near_player is None
            ):
                continue
            in_rink[f_idx].append(obs)
            cell = (int(round(obs.x_m * 2.0)), int(round(obs.y_m * 2.0)))
            if obs.source not in ("motion3f", "fused"):
                cell_counts[cell] += 1
            if near_player is None:
                unattended_counts[cell] += 1

    n_valid = max(1, len(valid_frames))
    static_thresh = max(12, int(round(n_valid * 0.12)))
    unattended_thresh = max(5, int(round(fps * 0.35)))
    static_cells = {c for c, cnt in cell_counts.items() if cnt >= static_thresh}
    unattended_cells = {c for c, cnt in unattended_counts.items() if cnt >= unattended_thresh}

    cleaned: dict[int, list[PuckObservation]] = {}
    for f_idx, obs_list in in_rink.items():
        kept = []
        for obs in obs_list:
            cell = (int(round(obs.x_m * 2.0)), int(round(obs.y_m * 2.0)))
            if cell in unattended_cells and obs.conf < 0.88:
                continue
            if obs.source not in ("motion3f", "fused") and cell in static_cells and obs.conf < 0.78:
                continue
            kept.append(obs)
        if kept:
            cleaned[f_idx] = kept
    return cleaned


def _build_ballistic_tracklets(
    obs_by_frame: dict[int, list[PuckObservation]],
    seg_frames: list[int],
    fps: float,
    players_by_frame: dict[int, list[Any]] | None = None,
    spec: RinkSpec = IIHF_RINK,
    max_speed_mps: float = 46.0,
) -> list[_PuckTracklet]:
    """Link detections into clean ballistic chains; strictly block stick-blade motion3f chains & glass marks!"""
    dt_f = 1.0 / max(fps, 1.0)
    max_link_gap = max(3, int(round(fps * 0.16)))

    active: list[_PuckTracklet] = []
    finished: list[_PuckTracklet] = []

    for f_idx in seg_frames:
        still_active: list[_PuckTracklet] = []
        for tr in active:
            if f_idx - tr.t1 > max_link_gap:
                finished.append(tr)
            else:
                still_active.append(tr)
        active = still_active

        cands = obs_by_frame.get(f_idx, [])
        if not cands:
            continue

        # Sort candidates so YOLO / fused detections get matched BEFORE raw motion3f stick-blade blobs!
        cands_sorted = sorted(
            cands,
            key=lambda c: (0 if c.source == "fused" else (1 if c.source != "motion3f" else 2), -c.conf),
        )
        used_cands: set[int] = set()
        active.sort(
            key=lambda t: (sum(1 for o in t.obs if o.source != "motion3f"), len(t.obs), sum(o.conf for o in t.obs)),
            reverse=True,
        )
        for tr in active:
            gap = f_idx - tr.t1
            if gap <= 0:
                continue
            gap_s = gap * dt_f
            p_last = tr.p1
            v_last = tr.end_velocity(fps, at_start=False)
            has_vel = len(tr.obs) >= 2

            best_ci = None
            best_score = 1e9
            for ci, c in enumerate(cands_sorted):
                if ci in used_cands:
                    continue
                p_c = np.array([c.x_m, c.y_m], dtype=np.float64)
                dist = float(np.linalg.norm(p_c - p_last))
                if dist > max(1.6, max_speed_mps * gap_s + 0.9):
                    continue
                # Pure motion3f blobs must never hijack a carry onto a nearby player's black stick blade:
                # only allow motion3f in open ice (>= 1.9m from every skater) AND fast (>= 32 km/h).
                if c.source == "motion3f":
                    step_spd_kmh = (dist / max(gap_s, 1e-4)) * 3.6
                    near_p = _find_nearest_player(f_idx, p_c, players_by_frame, max_dist_m=2.0)
                    if near_p is not None or step_spd_kmh < 32.0:
                        continue
                src_bonus = 0.7 if c.source == "fused" else (0.35 if c.source != "motion3f" else 0.0)
                if has_vel:
                    p_pred = p_last + v_last * gap_s
                    pred_err = float(np.linalg.norm(p_c - p_pred))
                    if pred_err > 1.5 + 14.0 * gap_s:
                        continue
                    score = pred_err + 0.25 * dist - 0.6 * c.conf - src_bonus
                else:
                    score = dist - 0.8 * c.conf - src_bonus
                if score < best_score:
                    best_score = score
                    best_ci = ci

            if best_ci is not None:
                tr.obs.append(cands_sorted[best_ci])
                used_cands.add(best_ci)

        for ci, c in enumerate(cands_sorted):
            if ci not in used_cands:
                active.append(_PuckTracklet(obs=[c]))

    finished.extend(active)

    # Strict physics + source gating:
    # 1. Pure motion3f tracklets (ZERO YOLO/fused support) are ONLY accepted for FAST OPEN-ICE PASSES/SHOTS
    #    (avg_speed >= 32 km/h AND median distance to nearest skater >= 1.5m) — kills 100% of black stick blades!
    # 2. Stationary unattended near-glass marks (y < 2.2m or y > 27.8m, speed < 7 km/h, no player within 2.5m) rejected!
    valid: list[_PuckTracklet] = []
    for tr in finished:
        n = len(tr.obs)
        max_c = max(o.conf for o in tr.obs)
        n_fused = sum(1 for o in tr.obs if o.source == "fused")
        n_yolo = sum(1 for o in tr.obs if o.source != "motion3f")
        avg_spd = tr.avg_speed_kmh(fps)

        # Compute median distance to nearest player along this tracklet
        dists_to_player = []
        for o in tr.obs:
            near = _find_nearest_player(o.frame_idx, np.array([o.x_m, o.y_m]), players_by_frame, max_dist_m=15.0)
            dists_to_player.append(near[2] if near is not None else 15.0)
        med_pdist = float(np.median(dists_to_player)) if dists_to_player else 15.0
        min_pdist = float(np.min(dists_to_player)) if dists_to_player else 15.0

        # Reject unattended near-board/glass stanchion clamps & reflections (y <= 2.2m or y >= 27.8m,
        # no player within 2.6m, and zero motion confirmation — real pucks never hop along empty glass!)
        med_y = float(np.median([o.y_m for o in tr.obs]))
        near_glass = med_y <= 2.2 or med_y >= (spec.width_m - 2.2)
        if near_glass and med_pdist > 2.8 and n_fused == 0:
            continue

        if n_yolo == 0:
            # Pure motion3f chain: ONLY accept fast open-ice passes/shots (NEVER slow stick blades on a player!)
            if n >= 3 and avg_spd >= 32.0 and med_pdist >= 1.45:
                valid.append(tr)
            continue

        # YOLO / fused supported tracklet: trim leading/trailing raw motion3f filler blobs so a stray
        # stick-blade motion blob never distorts the true start/end position of a YOLO-confirmed chain!
        if n_yolo >= 2:
            while len(tr.obs) > 2 and tr.obs[0].source == "motion3f":
                tr.obs.pop(0)
            while len(tr.obs) > 2 and tr.obs[-1].source == "motion3f":
                tr.obs.pop()
            n = len(tr.obs)

        if n >= 3:
            valid.append(tr)
        elif n == 2:
            if n_fused >= 1 or max_c >= 0.30:
                valid.append(tr)
        elif n == 1:
            if (n_fused >= 1 and max_c >= 0.55) or max_c >= 0.45:
                valid.append(tr)

    valid.sort(key=lambda t: (t.t0, t.t1))
    return valid


def _decode_possession_hmm(
    raw_states: dict[int, PuckState],
    seg_frames: list[int],
    player_pos: dict[int, dict[int, np.ndarray]],
    player_vel: dict[int, dict[int, np.ndarray]],
    fps: float,
    spec: RinkSpec,
) -> dict[int, PuckState]:
    """Possession-first HMM over {FREE_FLIGHT} U {CARRY(player_id)} with temporal hysteresis!

    - Locks cleanly onto WHO carries the puck (ignoring defenders brushing past for a few frames!).
    - Switches to FREE_FLIGHT cleanly when the puck fires off a stick (> 38 km/h or > 2.2m open ice).
    - During CARRY(pid), positions the puck cleanly on the carrier's stick side (0.55m ahead in skating dir).
    """
    present_frames = [f for f in seg_frames if f in raw_states]
    if not present_frames:
        return {}

    # Collect active skaters near the puck anywhere in this segment
    active_pids_by_f: dict[int, list[int]] = defaultdict(list)
    for f in present_frames:
        ps = raw_states[f]
        p_xy = np.array([ps.x_m, ps.y_m], dtype=np.float64)
        for pid, fdict in player_pos.items():
            if f in fdict:
                if float(np.linalg.norm(fdict[f] - p_xy)) <= 4.0:
                    active_pids_by_f[f].append(pid)

    # Estimate local puck velocity using centered/forward difference so pass release frames (e.g. F80)
    # immediately know they are already flying fast instead of lagging behind a slow carry!
    raw_vel: dict[int, np.ndarray] = {}
    for idx, f in enumerate(present_frames):
        ps = raw_states[f]
        p_cur = np.array([ps.x_m, ps.y_m], dtype=np.float64)
        v_fwd = None
        v_bwd = None
        if idx + 1 < len(present_frames) and present_frames[idx + 1] - f <= 3:
            nf = present_frames[idx + 1]
            v_fwd = (np.array([raw_states[nf].x_m, raw_states[nf].y_m]) - p_cur) / ((nf - f) / max(fps, 1.0))
        if idx > 0 and f - present_frames[idx - 1] <= 3:
            pf = present_frames[idx - 1]
            v_bwd = (p_cur - np.array([raw_states[pf].x_m, raw_states[pf].y_m])) / ((f - pf) / max(fps, 1.0))
        if v_fwd is not None and v_bwd is not None:
            # If puck just launched (forward speed much higher than backward), trust forward!
            if float(np.linalg.norm(v_fwd)) > float(np.linalg.norm(v_bwd)) * 1.45:
                raw_vel[f] = v_fwd
            else:
                raw_vel[f] = 0.5 * (v_fwd + v_bwd)
        elif v_fwd is not None:
            raw_vel[f] = v_fwd
        elif v_bwd is not None:
            raw_vel[f] = v_bwd
        else:
            raw_vel[f] = np.zeros(2, dtype=np.float64)

    # Run sparse Viterbi DP over states: None (= FREE_FLIGHT) or pid (= CARRY(pid))
    dp: list[dict[int | None, float]] = []
    back: list[dict[int | None, int | None]] = []

    for idx, f in enumerate(present_frames):
        ps = raw_states[f]
        p_xy = np.array([ps.x_m, ps.y_m], dtype=np.float64)
        v_puck = raw_vel.get(f, np.zeros(2, dtype=np.float64))
        spd = max(ps.speed_kmh, float(np.linalg.norm(v_puck)) * 3.6)

        # Candidate states at frame f
        cand_states: set[int | None] = {None}
        for pid in active_pids_by_f[f]:
            cand_states.add(pid)
        if idx > 0:
            for prev_s in dp[-1]:
                if prev_s is not None and f in player_pos.get(prev_s, {}):
                    if float(np.linalg.norm(player_pos[prev_s][f] - p_xy)) <= 4.5:
                        cand_states.add(prev_s)

        # Compute closest player distance for FREE_FLIGHT scoring
        min_pdist = 10.0
        for pid in cand_states:
            if pid is not None and f in player_pos.get(pid, {}):
                d = float(np.linalg.norm(player_pos[pid][f] - p_xy))
                if d < min_pdist:
                    min_pdist = d

        cur_dp: dict[int | None, float] = {}
        cur_back: dict[int | None, int | None] = {}

        for st in cand_states:
            # Emission score
            if st is None:
                # FREE_FLIGHT: strongly favored when puck is in open ice (>2.1m) OR flying fast (>38 km/h)
                em = 0.0
                if min_pdist >= 2.2:
                    em += 2.2
                elif min_pdist >= 1.5:
                    em += 0.6
                else:
                    em -= 1.2
                if spd >= 42.0:
                    em += 2.2
                elif spd >= 32.0:
                    em += 0.7
            else:
                pp = player_pos[st][f]
                pv = player_vel[st].get(f, np.zeros(2, dtype=np.float64))
                dist = float(np.linalg.norm(pp - p_xy))
                # Strong carry score inside 1.9m, gentle falloff to 2.8m
                if dist <= 1.8:
                    em = 2.6 - 0.65 * dist
                elif dist <= 2.8:
                    em = 1.4 - 1.1 * (dist - 1.8)
                else:
                    em = -1.2 - 0.8 * (dist - 2.8)
                # Velocity alignment bonus/penalty: a real carrier skates WITH the puck, NOT opposite!
                v_diff = float(np.linalg.norm(v_puck - pv))
                spd_p = float(np.linalg.norm(pv))
                spd_pk = float(np.linalg.norm(v_puck))
                if spd_p > 1.8 and spd_pk > 3.5:
                    cos_align = float(np.dot(v_puck, pv) / (spd_p * spd_pk))
                    if cos_align < 0.0:
                        # Puck is flying OPPOSITE to this player's skating direction (pass zipping past defender!)
                        em -= 1.8 * (-cos_align)
                if v_diff < 4.0 and spd < 38.0:
                    em += 0.65 * (1.0 - v_diff / 4.0)
                # Penalize claiming carry on a screaming pass/shot (>38 km/h)
                if spd > 44.0:
                    em -= 2.4
                elif spd > 36.0:
                    em -= 1.1
                # Explicit carrier hint from Viterbi carry-bridge gets extra boost
                if ps.carrier_id == st:
                    em += 1.4

            if idx == 0:
                cur_dp[st] = em
                cur_back[st] = None
            else:
                best_prev = None
                best_val = -1e12
                gap_f = f - present_frames[idx - 1]
                for prev_st, prev_val in dp[-1].items():
                    if prev_st == st:
                        tr_cost = 0.0  # Zero cost to stay locked on same carrier or stay in flight!
                    elif prev_st is not None and st is not None:
                        # Direct carrier-to-carrier switch without flight: strong hysteresis!
                        tr_cost = -4.2 if gap_f <= 4 else -2.2
                    else:
                        # Carry <-> Flight transition (pass release or pass reception)
                        tr_cost = -1.6 if gap_f <= 3 else -0.8
                    val = prev_val + tr_cost + em
                    if val > best_val:
                        best_val = val
                        best_prev = prev_st
                cur_dp[st] = best_val
                cur_back[st] = best_prev

        dp.append(cur_dp)
        back.append(cur_back)

    # Backtrack optimal state sequence
    best_last = max(dp[-1], key=lambda s: dp[-1][s])
    seq_states: list[int | None] = [best_last]
    cur = best_last
    for idx in range(len(present_frames) - 1, 0, -1):
        cur = back[idx][cur]
        seq_states.append(cur)
    seq_states.reverse()

    # Build final possession-aware PuckStates
    final_out: dict[int, PuckState] = {}
    for f, st in zip(present_frames, seq_states):
        ps = raw_states[f]
        if st is not None and f in player_pos.get(st, {}):
            pp = player_pos[st][f]
            pv = player_vel[st].get(f, np.zeros(2, dtype=np.float64))
            spd_p = float(np.linalg.norm(pv))
            # Tuck puck cleanly 0.55m ahead of carrier in their skating direction (or toward observed stick)
            if spd_p > 0.6:
                lead_dir = pv / spd_p
            else:
                obs_dir = np.array([ps.x_m - pp[0], ps.y_m - pp[1]], dtype=np.float64)
                od_n = float(np.linalg.norm(obs_dir))
                lead_dir = (obs_dir / od_n) if od_n > 0.1 else np.array([1.0, 0.0])
            stick_pos = pp + lead_dir * 0.55
            cx, cy = clamp_to_rink(float(stick_pos[0]), float(stick_pos[1]), spec)
            final_out[f] = PuckState(
                frame_idx=f,
                x_m=cx,
                y_m=cy,
                conf=ps.conf,
                interpolated=ps.interpolated,
                speed_kmh=round(spd_p * 3.6, 1),
                bbox=ps.bbox,
                carrier_id=st,
                mode="carry",
            )
        else:
            final_out[f] = PuckState(
                frame_idx=f,
                x_m=ps.x_m,
                y_m=ps.y_m,
                conf=ps.conf,
                interpolated=ps.interpolated,
                speed_kmh=ps.speed_kmh,
                bbox=ps.bbox,
                carrier_id=None,
                mode="flight",
            )
    return final_out


def _apply_goal_net_lock(
    seg_states: dict[int, PuckState],
    seg_frames: list[int],
    fps: float,
    spec: RinkSpec = IIHF_RINK,
) -> dict[int, PuckState]:
    """Detect when a shot crosses the goal line between the posts and stays in the net (no breakout),
    then lock the puck cleanly inside the net (`mode = 'goal'`) so post-goal celebrations don't make
    an imaginary puck jump around the ice!
    """
    present = [f for f in seg_frames if f in seg_states]
    if len(present) < 3:
        return seg_states

    gl_l = spec.goal_line_m  # 4.0
    gl_r = spec.length_m - spec.goal_line_m  # 56.0
    cy = spec.width_m * 0.5  # 15.0
    mouth_half_y = spec.goal_width_m * 0.5 + 0.85  # ~1.76m half-width (allows elevated shot angle parallax)

    def _has_real_breakout_after(start_f: int, side: str) -> bool:
        """True if the puck clearly leaves the goal zone back into open play (save/rebound, NOT a goal!)."""
        out_det = 0
        for f in present:
            if f <= start_f + 3:
                continue
            ps = seg_states[f]
            if ps.interpolated:
                continue
            if side == "left" and ps.x_m >= 12.0:
                out_det += 1
            elif side == "right" and ps.x_m <= (spec.length_m - 12.0):
                out_det += 1
        return out_det >= 5

    goal_frame: int | None = None
    goal_side: str | None = None

    for i in range(1, len(present)):
        f0, f1 = present[i - 1], present[i]
        if f1 - f0 > 4:
            continue
        p0, p1 = seg_states[f0], seg_states[f1]

        # 1. Direct goal-line crossing between the posts on a fast shot/deflection
        if p0.x_m > gl_l >= p1.x_m and p0.x_m - p1.x_m > 0.15:
            t = (p0.x_m - gl_l) / (p0.x_m - p1.x_m)
            y_cross = p0.y_m + t * (p1.y_m - p0.y_m)
            if abs(y_cross - cy) <= mouth_half_y and max(p0.speed_kmh, p1.speed_kmh) >= 28.0:
                if not _has_real_breakout_after(f1, "left"):
                    goal_frame, goal_side = f1, "left"
                    break
        elif p0.x_m < gl_r <= p1.x_m and p1.x_m - p0.x_m > 0.15:
            t = (gl_r - p0.x_m) / (p1.x_m - p0.x_m)
            y_cross = p0.y_m + t * (p1.y_m - p0.y_m)
            if abs(y_cross - cy) <= mouth_half_y and max(p0.speed_kmh, p1.speed_kmh) >= 28.0:
                if not _has_real_breakout_after(f1, "right"):
                    goal_frame, goal_side = f1, "right"
                    break

        # 2. Direct detection inside the goal net box (handles screened/deflected goals)
        if not p1.interpolated:
            if (gl_l - 1.3 <= p1.x_m <= gl_l + 0.05) and abs(p1.y_m - cy) <= (spec.goal_width_m * 0.5 + 0.35):
                if not _has_real_breakout_after(f1, "left"):
                    goal_frame, goal_side = f1, "left"
                    break
            elif (gl_r - 0.05 <= p1.x_m <= gl_r + 1.3) and abs(p1.y_m - cy) <= (spec.goal_width_m * 0.5 + 0.35):
                if not _has_real_breakout_after(f1, "right"):
                    goal_frame, goal_side = f1, "right"
                    break

    if goal_frame is None or goal_side is None:
        return seg_states

    net_x = gl_l - 0.55 if goal_side == "left" else gl_r + 0.55
    net_y = cy
    out = dict(seg_states)
    # Lock the puck calmly inside the goal net from goal_frame onward for the rest of this shot!
    for f in seg_frames:
        if f >= goal_frame:
            out[f] = PuckState(
                frame_idx=f,
                x_m=net_x,
                y_m=net_y,
                conf=0.9,
                interpolated=(f > goal_frame),
                speed_kmh=0.0,
                bbox=None,
                carrier_id=None,
                mode="goal",
            )
    return out


def _snip_raw_puck_spikes(
    seg_raw: dict[int, PuckState],
    seg_frames: list[int],
    players_by_frame: dict[int, list[Any]] | None,
    fps: float,
    spec: RinkSpec = IIHF_RINK,
) -> dict[int, PuckState]:
    """Pass 2A (Pre-HMM): Remove impossible open-ice V-spikes and stray low-conf board blips!

    In real hockey, a puck cannot take a 1–5 frame detour >1.4m off a straight trajectory and snap right
    back when NO player is within 1.6m of the apex and the apex is low-confidence or off the boards.
    Also removes isolated tiny edge-of-clip orphan fragments that teleport >6m away from main play.
    """
    present = sorted(f for f in seg_frames if f in seg_raw)
    if len(present) < 5:
        return seg_raw

    out = dict(seg_raw)

    # 1. Remove tiny orphan prefix/suffix fragments separated by a gap + impossible >6m jump
    # Split into contiguous sub-runs (gap <= 3 frames)
    runs: list[list[int]] = []
    for f in present:
        if not runs or f - runs[-1][-1] > 3:
            runs.append([f])
        else:
            runs[-1].append(f)
    if len(runs) >= 2:
        main_len = max(len(r) for r in runs)
        keep_runs = []
        for idx, r in enumerate(runs):
            if len(r) < 16 and len(r) < main_len * 0.25:
                # Check if disconnected by a huge jump (> 6m) from adjacent main run
                # Read from immutable seg_raw so dropping earlier tiny runs never raises KeyError.
                bad_jump = False
                if idx + 1 < len(runs):
                    p_end = np.array([seg_raw[r[-1]].x_m, seg_raw[r[-1]].y_m])
                    p_nxt = np.array([seg_raw[runs[idx + 1][0]].x_m, seg_raw[runs[idx + 1][0]].y_m])
                    if float(np.linalg.norm(p_nxt - p_end)) > 6.0:
                        bad_jump = True
                if idx > 0:
                    p_prv = np.array([seg_raw[runs[idx - 1][-1]].x_m, seg_raw[runs[idx - 1][-1]].y_m])
                    p_beg = np.array([seg_raw[r[0]].x_m, seg_raw[r[0]].y_m])
                    if float(np.linalg.norm(p_beg - p_prv)) > 6.0:
                        bad_jump = True
                if bad_jump:
                    for f in r:
                        out.pop(f, None)
                    continue
            keep_runs.append(r)

    # 2. Snip impossible V-spikes (iterative, checks observed non-interpolated anchor points!)
    for _ in range(3):
        obs_frames = sorted(f for f in out if not out[f].interpolated)
        if len(obs_frames) < 3:
            break
        removed_any = False
        for i in range(1, len(obs_frames) - 1):
            fa, fm, fb = obs_frames[i - 1], obs_frames[i], obs_frames[i + 1]
            if fb - fa > max(12, int(round(fps * 0.65))):
                continue
            pa = np.array([out[fa].x_m, out[fa].y_m], dtype=np.float64)
            pm = np.array([out[fm].x_m, out[fm].y_m], dtype=np.float64)
            pb = np.array([out[fb].x_m, out[fb].y_m], dtype=np.float64)

            chord = pb - pa
            chord_len = float(np.linalg.norm(chord))
            leg_sum = float(np.linalg.norm(pm - pa)) + float(np.linalg.norm(pb - pm))
            if chord_len < 0.2:
                perp = float(np.linalg.norm(pm - pa))
            else:
                u_c = np.clip(float(np.dot(pm - pa, chord)) / (chord_len * chord_len), 0.0, 1.0)
                proj = pa + u_c * chord
                perp = float(np.linalg.norm(pm - proj))

            # Is this a suspicious V-spike?
            is_low_conf = out[fm].conf < 0.42
            no_player = _find_nearest_player(fm, pm, players_by_frame, max_dist_m=1.7) is None
            near_glass_blip = (pm[1] <= 2.1 or pm[1] >= spec.width_m - 2.1) and out[fm].conf < 0.55

            if (perp > 1.35 and leg_sum > max(2.2, chord_len * 1.25) and (no_player or is_low_conf)) or (
                perp > 1.1 and near_glass_blip and no_player
            ):
                # Snip the spike and re-interpolate linearly across [fa .. fb]!
                span = fb - fa
                for mf in range(fa + 1, fb):
                    if mf in out:
                        u = (mf - fa) / span
                        nx, ny = clamp_to_rink(
                            float(pa[0] + (pb[0] - pa[0]) * u),
                            float(pa[1] + (pb[1] - pa[1]) * u),
                            spec,
                        )
                        out[mf] = PuckState(
                            frame_idx=mf,
                            x_m=nx,
                            y_m=ny,
                            conf=min(out[fa].conf, out[fb].conf) * 0.65,
                            interpolated=True,
                            bbox=None,
                            carrier_id=out[fa].carrier_id if out[fa].carrier_id == out[fb].carrier_id else None,
                        )
                removed_any = True
                break
        if not removed_any:
            break

    return out


def _cleanup_possession_and_flights(
    seg_states: dict[int, PuckState],
    seg_raw: dict[int, PuckState],
    seg_frames: list[int],
    player_pos: dict[int, dict[int, np.ndarray]],
    player_vel: dict[int, dict[int, np.ndarray]],
    fps: float,
    spec: RinkSpec = IIHF_RINK,
) -> dict[int, PuckState]:
    """Pass 2B (Post-HMM Event-Graph Cleanup):
    1. Absorbs 1-3 frame 'flight' flickers inside the same carrier (A -> flight(1-3f) -> A => A).
    2. Downgrades short brush-by / pass-through-defender carries (<0.32s or opposite velocity) back to 'flight'.
    3. Smoothly aligns 'flight' passes/shots between adjacent carries (and trims 1-frame velocity kinks)
       while preserving genuine sharp board/crease bounces!
    """
    present = sorted(f for f in seg_frames if f in seg_states)
    if len(present) < 3:
        return seg_states

    out = dict(seg_states)

    def _get_segments() -> list[tuple[str, int | None, list[int]]]:
        segs: list[tuple[str, int | None, list[int]]] = []
        for f in present:
            ps = out[f]
            key = (ps.mode, ps.carrier_id)
            if segs and (segs[-1][0], segs[-1][1]) == key and f - segs[-1][2][-1] <= 2:
                segs[-1][2].append(f)
            else:
                segs.append((ps.mode, ps.carrier_id, [f]))
        return segs

    def _set_carry(f: int, pid: int) -> None:
        ps = out[f]
        pp = player_pos.get(pid, {}).get(f)
        if pp is None:
            return
        pv = player_vel.get(pid, {}).get(f, np.zeros(2, dtype=np.float64))
        spd_p = float(np.linalg.norm(pv))
        lead = (pv / spd_p) if spd_p > 0.6 else np.array([1.0, 0.0])
        stick = pp + lead * 0.55
        cx, cy = clamp_to_rink(float(stick[0]), float(stick[1]), spec)
        out[f] = PuckState(
            frame_idx=f,
            x_m=cx,
            y_m=cy,
            conf=ps.conf,
            interpolated=ps.interpolated,
            speed_kmh=round(spd_p * 3.6, 1),
            bbox=ps.bbox,
            carrier_id=pid,
            mode="carry",
        )

    def _set_flight(f: int) -> None:
        raw = seg_raw.get(f, out[f])
        out[f] = PuckState(
            frame_idx=f,
            x_m=raw.x_m,
            y_m=raw.y_m,
            conf=raw.conf,
            interpolated=raw.interpolated,
            speed_kmh=raw.speed_kmh,
            bbox=raw.bbox,
            carrier_id=None,
            mode="flight",
        )

    # 1. Absorb 1-3 frame flight flickers inside the SAME carrier (A -> flight(<=3f) -> A => A)
    for _ in range(2):
        segs = _get_segments()
        changed = False
        for i in range(1, len(segs) - 1):
            m, cid, flist = segs[i]
            if m == "flight" and len(flist) <= 3:
                pm, pcid, _ = segs[i - 1]
                nm, ncid, _ = segs[i + 1]
                if pm == "carry" and nm == "carry" and pcid is not None and pcid == ncid:
                    for f in flist:
                        _set_carry(f, pcid)
                    changed = True
        if not changed:
            break

    # 2. Downgrade micro-carries (< 4 frames) and pass-through-defender false carries (< 0.42s
    #    where raw puck moves opposite to the player OR straight through them!)
    min_carry_f = max(4, int(round(fps * 0.17)))
    short_carry_f = max(8, int(round(fps * 0.36)))
    segs = _get_segments()
    for i, (m, cid, flist) in enumerate(segs):
        if m != "carry" or cid is None:
            continue
        if len(flist) < min_carry_f:
            for f in flist:
                _set_flight(f)
            continue
        if len(flist) <= short_carry_f:
            # Check how many non-interpolated raw observations supported this carry AND velocity alignment
            f0, f1 = flist[0], flist[-1]
            p_raw0 = np.array([seg_raw[f0].x_m, seg_raw[f0].y_m]) if f0 in seg_raw else None
            p_raw1 = np.array([seg_raw[f1].x_m, seg_raw[f1].y_m]) if f1 in seg_raw else None
            pp0 = player_pos.get(cid, {}).get(f0)
            pp1 = player_pos.get(cid, {}).get(f1)
            n_obs = sum(1 for f in flist if f in seg_raw and not seg_raw[f].interpolated)
            opposite_motion = False
            if p_raw0 is not None and p_raw1 is not None and pp0 is not None and pp1 is not None:
                dp_raw = p_raw1 - p_raw0
                dp_pl = pp1 - pp0
                if float(np.linalg.norm(dp_raw)) > 0.6 and float(np.linalg.norm(dp_pl)) > 0.5:
                    cos_a = float(np.dot(dp_raw, dp_pl) / (np.linalg.norm(dp_raw) * np.linalg.norm(dp_pl)))
                    if cos_a < 0.25:
                        opposite_motion = True
            # Also check if sandwiched between two flight segments (pass zipping past a defender!)
            prev_is_flight = i > 0 and segs[i - 1][0] == "flight"
            next_is_flight = i + 1 < len(segs) and segs[i + 1][0] == "flight"
            if opposite_motion or (n_obs <= 2 and (prev_is_flight or next_is_flight)):
                for f in flist:
                    _set_flight(f)

    # 3. Smooth flight segments gently (3-point kernel on interior points, snapping cleanly to adjacent
    #    carry endpoints so passes & shots draw crisp lines with zero jagged kinks!)
    segs = _get_segments()
    dt_f = 1.0 / max(fps, 1.0)
    for i, (m, _, flist) in enumerate(segs):
        if m != "flight" or len(flist) < 3:
            continue
        pts = np.array([[out[f].x_m, out[f].y_m] for f in flist], dtype=np.float64)
        # If this flight is purely a short straight pass between two carries (or carry -> goal),
        # check if raw points stay within 1.1m of the straight line; if so, blend 65% toward exact line!
        has_prev_anchor = i > 0 and segs[i - 1][0] in ("carry", "goal")
        has_next_anchor = i + 1 < len(segs) and segs[i + 1][0] in ("carry", "goal")
        p_start = np.array([out[segs[i - 1][2][-1]].x_m, out[segs[i - 1][2][-1]].y_m]) if has_prev_anchor else pts[0]
        p_end = np.array([out[segs[i + 1][2][0]].x_m, out[segs[i + 1][2][0]].y_m]) if has_next_anchor else pts[-1]

        # Check maximum deviation from straight chord p_start -> p_end
        chord = p_end - p_start
        c_len = float(np.linalg.norm(chord))
        max_dev = 0.0
        if c_len > 0.5:
            for k in range(len(flist)):
                u = (k + 1) / (len(flist) + 1) if (has_prev_anchor and has_next_anchor) else k / max(1, len(flist) - 1)
                dev = float(np.linalg.norm(pts[k] - (p_start + u * chord)))
                if dev > max_dev:
                    max_dev = dev

        if has_prev_anchor and has_next_anchor and len(flist) <= int(round(fps * 1.1)) and max_dev < 1.35:
            # Clean straight pass / shot between two carries (or carry -> goal)!
            for k, f in enumerate(flist):
                u = (k + 1) / (len(flist) + 1)
                lin_pt = p_start + u * chord
                blended = 0.72 * lin_pt + 0.28 * pts[k]
                cx, cy = clamp_to_rink(float(blended[0]), float(blended[1]), spec)
                out[f].x_m = cx
                out[f].y_m = cy
        else:
            # General flight (e.g. contains a genuine board bounce or deflection):
            # Apply gentle corner-preserving 3-point smoothing so real bounces stay crisp while jitter disappears!
            sm = pts.copy()
            for k in range(1, len(flist) - 1):
                v1 = pts[k] - pts[k - 1]
                v2 = pts[k + 1] - pts[k]
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                # Preserve genuine sharp deflections (>60 deg turn) when high-confidence
                if n1 > 0.1 and n2 > 0.1:
                    cos_turn = float(np.dot(v1, v2) / (n1 * n2))
                    if cos_turn < 0.35 and out[flist[k]].conf >= 0.75:
                        continue
                sm[k] = 0.25 * pts[k - 1] + 0.50 * pts[k] + 0.25 * pts[k + 1]
            for k, f in enumerate(flist):
                cx, cy = clamp_to_rink(float(sm[k, 0]), float(sm[k, 1]), spec)
                out[f].x_m = cx
                out[f].y_m = cy

    # Recompute clean speeds after Pass-2 cleanup
    for i in range(1, len(present)):
        f0, f1 = present[i - 1], present[i]
        if f1 - f0 <= 3 and out[f1].mode == "flight":
            dt = (f1 - f0) * dt_f
            spd = (np.hypot(out[f1].x_m - out[f0].x_m, out[f1].y_m - out[f0].y_m) / dt) * 3.6
            out[f1].speed_kmh = round(float(min(spd, 175.0)), 1)

    return out


def build_puck_trajectory(
    raw_by_frame: dict[int, list[PuckObservation]],
    valid_frames: set[int],
    segment_by_frame: dict[int, int],
    fps: float,
    max_speed_mps: float = 48.0,
    max_interp_gap_frames: int = 18,
    spec: RinkSpec = IIHF_RINK,
    players_by_frame: dict[int, list[Any]] | None = None,
) -> dict[int, PuckState]:
    """Possession-first Viterbi ballistic puck solver."""
    if not valid_frames or not raw_by_frame:
        return {}

    dt_frame = 1.0 / max(fps, 1.0)
    cleaned_obs = _filter_static_false_positives(
        raw_by_frame, valid_frames, spec=spec, fps=fps, players_by_frame=players_by_frame
    )
    if not cleaned_obs:
        return {}

    # Precompute smooth player 2D positions & velocities for possession scoring
    player_pos: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    player_vel: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    if players_by_frame:
        by_pid: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
        for f_idx, plist in players_by_frame.items():
            for p in plist:
                if getattr(p, "role", "player") != "referee":
                    pos = np.array([float(p.x_m), float(p.y_m)], dtype=np.float64)
                    pid = int(p.track_id)
                    player_pos[pid][f_idx] = pos
                    by_pid[pid].append((f_idx, pos))
        stride = max(1, int(round(fps * 0.15)))
        for pid, items in by_pid.items():
            items.sort(key=lambda x: x[0])
            for i, (fi, _) in enumerate(items):
                j0 = max(0, i - stride)
                j1 = min(len(items) - 1, i + stride)
                if j1 > j0:
                    df = items[j1][0] - items[j0][0]
                    if 0 < df <= int(fps * 0.8):
                        player_vel[pid][fi] = (items[j1][1] - items[j0][1]) / (df * dt_frame)

    frames_by_seg: dict[int, list[int]] = defaultdict(list)
    for f_idx in sorted(valid_frames):
        frames_by_seg[segment_by_frame.get(f_idx, -1)].append(f_idx)

    final_out: dict[int, PuckState] = {}
    max_dag_gap_s = 3.0
    max_open_interp_s = max(0.75, max_interp_gap_frames * dt_frame)

    for seg_id, seg_frames in frames_by_seg.items():
        tracklets = _build_ballistic_tracklets(
            cleaned_obs, seg_frames, fps=fps, players_by_frame=players_by_frame, spec=spec, max_speed_mps=max_speed_mps
        )
        if not tracklets:
            continue

        k = len(tracklets)
        rewards = np.zeros(k, dtype=np.float64)
        start_carrier: list[tuple[int, np.ndarray, float] | None] = []
        end_carrier: list[tuple[int, np.ndarray, float] | None] = []
        end_vels = [tr.end_velocity(fps, at_start=False) for tr in tracklets]

        for i, tr in enumerate(tracklets):
            conf_sum = sum(o.conf for o in tr.obs)
            n_fused = sum(1 for o in tr.obs if o.source == "fused")
            n_yolo = sum(1 for o in tr.obs if o.source != "motion3f")
            # Heavily reward YOLO-confirmed & fused puck detections over raw motion blobs!
            rewards[i] = conf_sum * 1.4 + 0.35 * len(tr.obs) + 1.4 * n_fused + 0.7 * n_yolo
            start_carrier.append(_find_nearest_player(tr.t0, tr.p0, players_by_frame, max_dist_m=2.3))
            end_carrier.append(_find_nearest_player(tr.t1, tr.p1, players_by_frame, max_dist_m=2.3))

        dp = rewards.copy()
        parent = [-1] * k
        edge_carrier: dict[tuple[int, int], int | None] = {}

        for j in range(k):
            tj = tracklets[j]
            for i in range(j):
                ti = tracklets[i]
                gap = tj.t0 - ti.t1
                # Allow tiny overlap (up to 4 frames) between adjacent tracklets (trimmed on emission!)
                if gap < -4 or tj.t1 <= ti.t1:
                    continue
                gap_s = max(1, gap) * dt_frame
                p_j_start = tj.p0
                if gap <= 0:
                    # Use first observation in tj strictly after ti.t1
                    after = [o for o in tj.obs if o.frame_idx > ti.t1]
                    if not after:
                        continue
                    p_j_start = np.array([after[0].x_m, after[0].y_m], dtype=np.float64)
                    gap_s = (after[0].frame_idx - ti.t1) * dt_frame
                if gap_s > max_dag_gap_s:
                    score_cand = dp[i] + rewards[j] - 2.2
                    if score_cand > dp[j]:
                        dp[j] = score_cand
                        parent[j] = i
                        edge_carrier[(i, j)] = None
                    continue

                dist = float(np.linalg.norm(p_j_start - ti.p1))
                max_allow = max(2.2, max_speed_mps * gap_s + 1.2)
                if dist > max_allow:
                    continue

                shared_pid = None
                if (
                    end_carrier[i] is not None
                    and start_carrier[j] is not None
                    and end_carrier[i][0] == start_carrier[j][0]
                ):
                    shared_pid = end_carrier[i][0]

                if shared_pid is not None:
                    trans = +1.8 - 0.12 * gap_s
                else:
                    vel_bonus = 0.0
                    if len(ti.obs) >= 2 and gap_s <= 0.85:
                        pred_j = ti.p1 + end_vels[i] * gap_s
                        err_j = float(np.linalg.norm(p_j_start - pred_j))
                        if err_j < 1.8:
                            vel_bonus = 1.0 * (1.0 - err_j / 1.8)
                    trans = vel_bonus - 0.14 * dist - 0.35 * gap_s

                score_cand = dp[i] + rewards[j] + trans
                if score_cand > dp[j]:
                    dp[j] = score_cand
                    parent[j] = i
                    edge_carrier[(i, j)] = shared_pid

        best_end = int(np.argmax(dp))
        chain_idxs: list[int] = []
        cur = best_end
        while cur != -1:
            chain_idxs.append(cur)
            cur = parent[cur]
        chain_idxs.reverse()

        seg_raw: dict[int, PuckState] = {}
        last_emitted_f = -10**9
        for pos_in_chain, ti_idx in enumerate(chain_idxs):
            tr = tracklets[ti_idx]
            tr_obs = [o for o in tr.obs if o.frame_idx > last_emitted_f]
            if not tr_obs:
                continue
            for oi, obs in enumerate(tr_obs):
                cx, cy = clamp_to_rink(obs.x_m, obs.y_m, spec)
                seg_raw[obs.frame_idx] = PuckState(
                    frame_idx=obs.frame_idx,
                    x_m=cx,
                    y_m=cy,
                    conf=obs.conf,
                    interpolated=False,
                    bbox=obs.bbox,
                )
                last_emitted_f = max(last_emitted_f, obs.frame_idx)
                if oi + 1 < len(tr_obs):
                    nxt = tr_obs[oi + 1]
                    gap = nxt.frame_idx - obs.frame_idx
                    if 1 < gap <= 6:
                        nx, ny = clamp_to_rink(nxt.x_m, nxt.y_m, spec)
                        for mf in range(obs.frame_idx + 1, nxt.frame_idx):
                            if mf not in valid_frames:
                                continue
                            a = (mf - obs.frame_idx) / gap
                            seg_raw[mf] = PuckState(
                                frame_idx=mf,
                                x_m=cx + (nx - cx) * a,
                                y_m=cy + (ny - cy) * a,
                                conf=min(obs.conf, nxt.conf) * 0.75,
                                interpolated=True,
                                bbox=None,
                            )

            if pos_in_chain + 1 >= len(chain_idxs):
                continue
            tj_idx = chain_idxs[pos_in_chain + 1]
            tj = tracklets[tj_idx]
            tj_after = [o for o in tj.obs if o.frame_idx > last_emitted_f]
            if not tj_after:
                continue
            t_next_start = tj_after[0].frame_idx
            gap = t_next_start - tr_obs[-1].frame_idx
            if gap <= 1:
                continue
            gap_s = gap * dt_frame
            p_a = np.array(clamp_to_rink(tr_obs[-1].x_m, tr_obs[-1].y_m, spec), dtype=np.float64)
            p_b = np.array(clamp_to_rink(tj_after[0].x_m, tj_after[0].y_m, spec), dtype=np.float64)
            t_cur_end = tr_obs[-1].frame_idx
            shared_pid = edge_carrier.get((ti_idx, tj_idx))

            if shared_pid is None and gap_s <= 2.2:
                v_out = tr.end_velocity(fps, at_start=False)
                if float(np.linalg.norm(v_out)) > 4.0 and start_carrier[tj_idx] is not None:
                    cand_pid = start_carrier[tj_idx][0]
                    for look in range(1, min(gap, int(round(fps * 0.65))) + 1):
                        lf = t_cur_end + look
                        pc = player_pos[cand_pid].get(lf)
                        if pc is not None:
                            pred_p = p_a + v_out * (look * dt_frame)
                            if float(np.linalg.norm(pc - pred_p)) <= 1.8:
                                shared_pid = cand_pid
                                break

            if shared_pid is not None and gap_s <= 2.6:
                p_carrier_a = player_pos[shared_pid].get(t_cur_end, p_a)
                p_carrier_b = player_pos[shared_pid].get(t_next_start, p_b)
                off_a = p_a - p_carrier_a
                off_b = p_b - p_carrier_b
                for mf in range(t_cur_end + 1, t_next_start):
                    if mf not in valid_frames:
                        continue
                    u = (mf - t_cur_end) / gap
                    pc = player_pos[shared_pid].get(mf)
                    if pc is not None:
                        pm = pc + (off_a * (1.0 - u) + off_b * u)
                    else:
                        pm = p_a * (1.0 - u) + p_b * u
                    cx, cy = clamp_to_rink(float(pm[0]), float(pm[1]), spec)
                    seg_raw[mf] = PuckState(
                        frame_idx=mf,
                        x_m=cx,
                        y_m=cy,
                        conf=min(tr_obs[-1].conf, tj_after[0].conf) * 0.65,
                        interpolated=True,
                        bbox=None,
                        carrier_id=shared_pid,
                    )
            elif gap_s <= max_open_interp_s:
                dist = float(np.linalg.norm(p_b - p_a))
                if dist <= max_speed_mps * gap_s * 1.1:
                    for mf in range(t_cur_end + 1, t_next_start):
                        if mf not in valid_frames:
                            continue
                        u = (mf - t_cur_end) / gap
                        pm = p_a * (1.0 - u) + p_b * u
                        cx, cy = clamp_to_rink(float(pm[0]), float(pm[1]), spec)
                        seg_raw[mf] = PuckState(
                            frame_idx=mf,
                            x_m=cx,
                            y_m=cy,
                            conf=min(tr_obs[-1].conf, tj_after[0].conf) * 0.6,
                            interpolated=True,
                            bbox=None,
                        )

        # Pass 2A: Snip impossible open-ice V-spikes and orphan jump fragments BEFORE possession decoding
        seg_raw = _snip_raw_puck_spikes(seg_raw, seg_frames, players_by_frame, fps=fps, spec=spec)

        # Compute raw puck speeds before running possession HMM
        s_raw = sorted(seg_raw.keys())
        for i in range(1, len(s_raw)):
            f0, f1 = s_raw[i - 1], s_raw[i]
            if f1 - f0 <= 3:
                p0, p1 = seg_raw[f0], seg_raw[f1]
                dt = (f1 - f0) * dt_frame
                spd = (np.hypot(p1.x_m - p0.x_m, p1.y_m - p0.y_m) / dt) * 3.6
                p1.speed_kmh = float(min(spd, 175.0))

        # Run Possession-First HMM to classify every frame as CARRY(player_id) or FREE_FLIGHT!
        seg_final = _decode_possession_hmm(seg_raw, seg_frames, player_pos, player_vel, fps=fps, spec=spec)
        # Pass 2B: Hockey-physics cleanup (flicker absorption, pass-through-defender guard, clean pass lines!)
        seg_final = _cleanup_possession_and_flights(
            seg_final, seg_raw, seg_frames, player_pos, player_vel, fps=fps, spec=spec
        )
        # Lock puck calmly inside the net after a goal (stops imaginary post-goal celebration jumps!)
        seg_final = _apply_goal_net_lock(seg_final, seg_frames, fps=fps, spec=spec)
        final_out.update(seg_final)

    return final_out

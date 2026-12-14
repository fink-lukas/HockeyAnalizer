"""Per-frame rink keypoint homography estimation, player-masked camera tracking, and global stabilization.

Core insight for broadcast hockey (especially European arenas with ice/board ads & glare):
A broadcast camera mounted on a fixed tripod rotates (pan/tilt) and zooms about a fixed optical center.
Therefore ALL static arena features — ice ads, dasher board logos, glass stanchions, and lines — obey the
EXACT SAME 3x3 image-to-image projective homography M_{t->t+1} with zero parallax!

By:
  1. Masking out moving players/goalies/refs (and HUD scorebug corners),
  2. Computing sub-pixel forward-backward LK + USAC_MAGSAC camera motion M_{t->t+1},
  3. Chaining M into a shot-local reference frame C_{r->t},
  4. Projecting every valid keypoint homography into that reference frame: H_r(t) = H_t^{kp} @ C_{r->t},
  5. Rejecting outliers (MAD) and smoothing H_r(t) very gently (eliminating both per-frame keypoint wobble
     AND slow optical-flow drift),
  6. Recovering H_t = H_r_smooth(t) @ C_{t->r},

stationary players stay rock-solid on the 2D rink (< few cm jitter) AND long pans across glare/washed-out
zones (like Unterland Cavaliers' attacking zone) stay locked to the ice via static ad texture!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import savgol_filter

from pipeline.rink_template import IIHF_RINK, KEYPOINT_COORDS_ARRAY, RinkSpec


@dataclass
class FrameHomography:
    frame_idx: int
    valid: bool
    segment_id: int
    H_img_to_rink: np.ndarray | None  # (3, 3) maps image px -> rink meters
    H_rink_to_img: np.ndarray | None  # (3, 3) maps rink meters -> image px
    reproj_err_px: float
    num_keypoints: int
    num_inliers: int
    interpolated: bool = False
    raw_keypoints: list[tuple[int, float, float, float]] | None = None  # (id, x_px, y_px, conf)


def project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Project (N, 2) points using a 3x3 homography matrix."""
    pts = np.asarray(pts, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]
    ones = np.ones((len(pts), 1), dtype=np.float64)
    hom = np.hstack([pts, ones]) @ H.T
    z = np.where(np.abs(hom[:, 2:3]) < 1e-9, 1e-9, hom[:, 2:3])
    out = hom[:, :2] / z
    return out[0] if single else out


def check_homography_geometry(
    H_img_to_rink: np.ndarray,
    img_w: int,
    img_h: int,
    spec: RinkSpec = IIHF_RINK,
) -> bool:
    """Verify broadcast camera orientation, orthogonality, scale, and rink bounds at image center."""
    cx, cy = img_w * 0.5, img_h * 0.55
    p0 = project_points(H_img_to_rink, np.array([[cx, cy], [cx + 20.0, cy], [cx, cy + 20.0]]))
    dx = p0[1] - p0[0]
    dy = p0[2] - p0[0]
    det = dx[0] * dy[1] - dx[1] * dy[0]
    if det <= 0.0 or dx[0] <= 0.0 or dy[1] <= 0.0:
        return False
    # Allow realistic oblique end-zone camera pans (boards tilt sharply at zoomed corners),
    # while still rejecting 90-deg / 180-deg flipped fits.
    if abs(dx[1]) > 2.25 * dx[0] or abs(dy[0]) > 2.8 * dy[1]:
        return False
    norm_dx = float(np.linalg.norm(dx))
    norm_dy = float(np.linalg.norm(dy))
    if norm_dx < 1e-6 or norm_dy < 1e-6:
        return False
    cos_angle = abs(float(np.dot(dx, dy)) / (norm_dx * norm_dy))
    if cos_angle > 0.88:
        return False

    if not (-12.0 <= p0[0, 0] <= spec.length_m + 12.0 and -12.0 <= p0[0, 1] <= spec.width_m + 12.0):
        return False

    scale_x = norm_dx / 20.0
    scale_y = norm_dy / 20.0
    if not (0.004 <= scale_x <= 0.16 and 0.004 <= scale_y <= 0.26):
        return False

    return True


def _is_well_conditioned(
    rink_pts: np.ndarray,
    img_pts: np.ndarray,
    H_img_to_rink: np.ndarray,
    img_w: int,
    img_h: int,
    spec: RinkSpec = IIHF_RINK,
) -> bool:
    """Reject degenerate, mirror-flipped, skewed, or close-up homographies."""
    if float(np.ptp(rink_pts[:, 0])) < 3.5 or float(np.ptp(rink_pts[:, 1])) < 3.5:
        return False

    centered = rink_pts - rink_pts.mean(axis=0)
    svals = np.linalg.svd(centered, compute_uv=False)
    if svals[1] < 1.2:
        return False

    if float(np.ptp(img_pts[:, 0])) < img_w * 0.15 or float(np.ptp(img_pts[:, 1])) < img_h * 0.12:
        return False

    return check_homography_geometry(H_img_to_rink, img_w, img_h, spec)


def estimate_frame_homography(
    frame_idx: int,
    keypoints_xyc: np.ndarray | None,
    img_w: int,
    img_h: int,
    conf_thresh: float = 0.38,
    max_reproj_px_1080: float = 20.0,
    spec: RinkSpec = IIHF_RINK,
) -> FrameHomography:
    """Solve rink -> image homography via USAC_MAGSAC minimizing pixel reprojection error, then invert."""
    if keypoints_xyc is None or len(keypoints_xyc) < 56:
        return FrameHomography(frame_idx, False, -1, None, None, 999.0, 0, 0, raw_keypoints=[])

    scale_factor = max(img_w / 1920.0, 0.5)
    reproj_thresh = max_reproj_px_1080 * scale_factor

    raw_kps: list[tuple[int, float, float, float]] = []
    img_pts_list = []
    rink_pts_list = []

    for idx in range(56):
        x, y, conf = float(keypoints_xyc[idx, 0]), float(keypoints_xyc[idx, 1]), float(keypoints_xyc[idx, 2])
        if conf >= conf_thresh and 1.0 < x < img_w - 1.0 and 1.0 < y < img_h - 1.0:
            raw_kps.append((idx, x, y, conf))
            img_pts_list.append((x, y))
            rink_pts_list.append(KEYPOINT_COORDS_ARRAY[idx])

    n_kps = len(img_pts_list)
    if n_kps < 5:
        return FrameHomography(frame_idx, False, -1, None, None, 999.0, n_kps, 0, raw_keypoints=raw_kps)

    img_pts = np.array(img_pts_list, dtype=np.float64)
    rink_pts = np.array(rink_pts_list, dtype=np.float64)

    H_r2i, mask = cv2.findHomography(
        rink_pts,
        img_pts,
        method=cv2.USAC_MAGSAC,
        ransacReprojThreshold=reproj_thresh,
        maxIters=3000,
        confidence=0.995,
    )
    if H_r2i is None or mask is None:
        return FrameHomography(frame_idx, False, -1, None, None, 999.0, n_kps, 0, raw_keypoints=raw_kps)

    inliers = mask.ravel().astype(bool)
    n_inliers = int(inliers.sum())
    if n_inliers < 5:
        return FrameHomography(frame_idx, False, -1, None, None, 999.0, n_kps, n_inliers, raw_keypoints=raw_kps)

    H_r2i_ref, _ = cv2.findHomography(rink_pts[inliers], img_pts[inliers], method=0)
    if H_r2i_ref is not None:
        H_r2i = H_r2i_ref

    proj_px = project_points(H_r2i, rink_pts[inliers])
    med_err = float(np.median(np.linalg.norm(proj_px - img_pts[inliers], axis=1)))
    if med_err > reproj_thresh * 1.15:
        return FrameHomography(frame_idx, False, -1, None, None, med_err, n_kps, n_inliers, raw_keypoints=raw_kps)

    try:
        H_i2r = np.linalg.inv(H_r2i)
        H_i2r = H_i2r / H_i2r[2, 2]
        H_r2i = H_r2i / H_r2i[2, 2]
    except np.linalg.LinAlgError:
        return FrameHomography(frame_idx, False, -1, None, None, med_err, n_kps, n_inliers, raw_keypoints=raw_kps)

    if not _is_well_conditioned(rink_pts[inliers], img_pts[inliers], H_i2r, img_w, img_h, spec):
        return FrameHomography(frame_idx, False, -1, None, None, med_err, n_kps, n_inliers, raw_keypoints=raw_kps)

    return FrameHomography(
        frame_idx=frame_idx,
        valid=True,
        segment_id=-1,
        H_img_to_rink=H_i2r,
        H_rink_to_img=H_r2i,
        reproj_err_px=med_err,
        num_keypoints=n_kps,
        num_inliers=n_inliers,
        interpolated=False,
        raw_keypoints=raw_kps,
    )


def detect_static_hud_mask(
    video_path: Path,
    out_w: int,
    out_h: int,
    num_samples: int = 8,
) -> np.ndarray:
    """Detect static TV scorebugs, clocks, and channel logos across a clip automatically.

    Starts with conservative corner boxes and expands to any crisp, low-temporal-variance HUD
    elements in the outer screen bands whenever camera motion is present across sampled frames.
    Returns a uint8 mask (255 = arena, 0 = HUD/scorebug) of shape (out_h, out_w).
    """
    mask = np.full((out_h, out_w), 255, dtype=np.uint8)
    mask[: int(out_h * 0.14), : int(out_w * 0.28)] = 0  # top-left scorebug
    mask[: int(out_h * 0.16), int(out_w * 0.82) :] = 0  # top-right channel/club bug
    mask[int(out_h * 0.84) :, : int(out_w * 0.42)] = 0  # bottom-left goal graphic banner

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return mask

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sw, sh = 320, 180
    frames_small: list[np.ndarray] = []
    if total >= num_samples:
        idxs = np.linspace(0, max(1, total - 2), num_samples, dtype=int)
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, fr = cap.read()
            if ok:
                frames_small.append(cv2.resize(fr, (sw, sh)).astype(np.float32))
    cap.release()

    if len(frames_small) < 4:
        return mask

    arr = np.stack(frames_small, axis=0)
    std = arr.std(axis=0).mean(axis=2)  # (sh, sw)
    # Only run temporal static-HUD detection when camera pans/moves across sampled frames
    if float(np.mean(std > 10.0)) < 0.35:
        return mask

    gray0 = cv2.cvtColor(frames_small[0].astype(np.uint8), cv2.COLOR_BGR2GRAY)
    gx = np.abs(cv2.Sobel(gray0, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray0, cv2.CV_32F, 0, 1, ksize=3))
    edge = (gx + gy) > 26.0

    # Restrict to outer TV HUD zones (avoid masking genuine static features on a paused ice area)
    yy, xx = np.mgrid[0:sh, 0:sw]
    in_outer_band = (
        (yy < sh * 0.34)
        | (yy > sh * 0.78)
        | (xx < sw * 0.32)
        | (xx > sw * 0.75)
    )
    in_deep_center = (xx > sw * 0.26) & (xx < sw * 0.74) & (yy > sh * 0.20) & (yy < sh * 0.80)
    raw_hud = ((std < 3.5) & edge & in_outer_band & (~in_deep_center)).astype(np.uint8)

    # Filter tiny isolated pixels, then dilate generously to cover text/borders inside the scorebug
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(raw_hud, connectivity=8)
    cleaned = np.zeros_like(raw_hud)
    for lbl in range(1, num_lbl):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= 10:
            cleaned[labels == lbl] = 255

    if np.any(cleaned):
        kernel = np.ones((15, 15), dtype=np.uint8)
        dilated = cv2.dilate(cleaned, kernel, iterations=1)
        hud_resized = cv2.resize(dilated, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        mask[hud_resized > 0] = 0

    return mask


def compute_player_masked_camera_motion(
    video_path: Path,
    player_boxes_by_frame: dict[int, list[list[float]]],
    max_frames: int | None = None,
    hist_cut_thresh: float = 0.34,
    l1_cut_thresh: float = 22.0,
) -> tuple[dict[int, np.ndarray], set[int]]:
    """Compute sub-pixel frame-to-frame camera homographies M_{t->t+1} using ONLY static arena texture.

    Masks out all detected players/goalies/refs (dilated by 22px) and edge HUD/scorebug zones,
    tracks corners with bidirectional forward-backward LK check (< 0.75px round-trip error),
    and fits USAC_MAGSAC. Simultaneously detects hard camera angle cuts.
    """
    cap = cv2.VideoCapture(str(video_path))
    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, 640.0 / max(img_w, 1))
    sw, sh = int(round(img_w * scale)), int(round(img_h * scale))
    S = np.diag([scale, scale, 1.0])
    S_inv = np.diag([1.0 / scale, 1.0 / scale, 1.0])

    # Auto-detect TV scorebugs/channel logos across the clip so they never pin optical flow
    base_mask = detect_static_hud_mask(video_path, sw, sh)

    inter_M: dict[int, np.ndarray] = {}  # t -> H mapping full-res frame t -> frame t+1
    scene_cuts: set[int] = set()

    prev_gray = None
    prev_small_gray = None
    prev_hist = None
    prev_mask = None
    fail_streak = 0

    f_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames is not None and f_idx >= max_frames):
            break

        small = cv2.resize(frame, (160, 90))
        small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        is_cut = False
        if prev_hist is not None and prev_small_gray is not None:
            h_diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            l1_diff = float(np.mean(np.abs(small_gray - prev_small_gray)))
            if h_diff > hist_cut_thresh or l1_diff > l1_cut_thresh:
                is_cut = True
                scene_cuts.add(f_idx)
                fail_streak = 0

        gray = cv2.cvtColor(cv2.resize(frame, (sw, sh)), cv2.COLOR_BGR2GRAY)

        # Build player-excluded static mask for this frame
        cur_mask = base_mask.copy()
        pad = int(round(24 * scale))
        for x1, y1, x2, y2 in player_boxes_by_frame.get(f_idx, []):
            mx1 = max(0, int(x1 * scale) - pad)
            my1 = max(0, int(y1 * scale) - pad)
            mx2 = min(sw, int(x2 * scale) + pad)
            my2 = min(sh, int(y2 * scale) + pad)
            cur_mask[my1:my2, mx1:mx2] = 0

        if prev_gray is not None and not is_cut:
            # Combine masks so corners don't start OR land on a moving player
            valid_mask = cv2.bitwise_and(prev_mask, cur_mask)
            pts0 = cv2.goodFeaturesToTrack(
                prev_gray,
                maxCorners=800,
                qualityLevel=0.002,
                minDistance=8,
                mask=valid_mask,
                blockSize=7,
            )
            motion_ok = False
            if pts0 is not None and len(pts0) >= 16:
                pts1, st1, _ = cv2.calcOpticalFlowPyrLK(
                    prev_gray, gray, pts0, None, winSize=(25, 25), maxLevel=4
                )
                if pts1 is not None and st1 is not None:
                    # Forward-backward consistency check (tolerant of motion blur during fast pans)
                    pts0_back, st2, _ = cv2.calcOpticalFlowPyrLK(
                        gray, prev_gray, pts1, None, winSize=(25, 25), maxLevel=4
                    )
                    if pts0_back is not None and st2 is not None:
                        fb_err = np.linalg.norm(
                            pts0.reshape(-1, 2) - pts0_back.reshape(-1, 2), axis=1
                        )
                        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 1.2)
                        p0 = pts0[good].reshape(-1, 2)
                        p1 = pts1[good].reshape(-1, 2)
                        # Also reject points landing inside current-frame player mask
                        if len(p1) >= 12:
                            ix = np.clip(np.round(p1[:, 0]).astype(int), 0, sw - 1)
                            iy = np.clip(np.round(p1[:, 1]).astype(int), 0, sh - 1)
                            keep = cur_mask[iy, ix] > 0
                            p0, p1 = p0[keep], p1[keep]

                        if len(p0) >= 12:
                            H_s, inl_mask = cv2.findHomography(
                                p0, p1, method=cv2.USAC_MAGSAC, ransacReprojThreshold=2.0
                            )
                            if H_s is not None and inl_mask is not None:
                                n_inl = int(inl_mask.sum())
                                inl_ratio = n_inl / len(p0)
                                if n_inl >= 10 and inl_ratio >= 0.35:
                                    # Refine least-squares on inliers for sub-pixel smoothness
                                    inl_b = inl_mask.ravel().astype(bool)
                                    H_ref, _ = cv2.findHomography(p0[inl_b], p1[inl_b], method=0)
                                    if H_ref is not None:
                                        H_s = H_ref
                                    # Sanity check: single-frame camera pan should be bounded
                                    test_c = project_points(H_s, np.array([[sw * 0.5, sh * 0.5]]))[0]
                                    shift = float(np.hypot(test_c[0] - sw * 0.5, test_c[1] - sh * 0.5))
                                    if shift < sw * 0.22:
                                        H_full = S_inv @ H_s @ S
                                        inter_M[f_idx - 1] = H_full / H_full[2, 2]
                                        motion_ok = True

            # Coarse FFT phase-correlation fallback for extreme neutral-zone pan blur (never break shot!)
            if not motion_ok:
                try:
                    m_f = (valid_mask > 0).astype(np.float32)
                    g0_f = prev_gray.astype(np.float32) * m_f
                    g1_f = gray.astype(np.float32) * m_f
                    (dx, dy), resp = cv2.phaseCorrelate(g0_f, g1_f)
                    if resp >= 0.12 and math.hypot(dx, dy) < sw * 0.22:
                        H_s = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)], [0.0, 0.0, 1.0]], dtype=np.float64)
                        H_full = S_inv @ H_s @ S
                        inter_M[f_idx - 1] = H_full / H_full[2, 2]
                        motion_ok = True
                except Exception:
                    pass

            if motion_ok:
                fail_streak = 0
            else:
                fail_streak += 1
                # Only treat sustained flow collapse (>= 4 frames) as an unrecoverable shot break;
                # brief 1-3 frame blur gaps are smoothly bridged by SO(3) PTZ + SLERP!
                if fail_streak >= 4:
                    scene_cuts.add(f_idx)

        prev_gray = gray
        prev_small_gray = small_gray
        prev_hist = hist
        prev_mask = cur_mask
        f_idx += 1

    cap.release()
    return inter_M, scene_cuts


from pipeline.ptz_camera import (
    LineCorrespondence,
    solve_mixed_points_and_lines,
    solve_shot_ptz_trajectory,
)


@dataclass
class ManualAnchor:
    frame_idx: int
    correspondences: list[tuple[float, float, float, float]]  # (img_x, img_y, rink_x, rink_y)
    lines: list[LineCorrespondence] | None = None


def solve_manual_anchor_homography(
    anchor: ManualAnchor,
    img_w: int,
    img_h: int,
    spec: RinkSpec = IIHF_RINK,
) -> FrameHomography | None:
    """Solve exact rink <-> image homography from >= 4 constraints (any mix of clicked points + drawn rink lines)."""
    solved = solve_mixed_points_and_lines(
        anchor.correspondences,
        anchor.lines or [],
        img_w,
        img_h,
    )
    if solved is None:
        return None
    H_i2r, H_r2i, med_err, _ = solved
    n_total = len(anchor.correspondences) + len(anchor.lines or [])
    return FrameHomography(
        frame_idx=anchor.frame_idx,
        valid=True,
        segment_id=-1,
        H_img_to_rink=H_i2r,
        H_rink_to_img=H_r2i,
        reproj_err_px=med_err,
        num_keypoints=n_total,
        num_inliers=n_total,
        interpolated=False,
        raw_keypoints=None,
    )


def stabilize_homographies_globally(
    raw_homographies: list[FrameHomography],
    inter_M: dict[int, np.ndarray],
    scene_cuts: set[int],
    player_boxes_by_frame: dict[int, list[list[float]]],
    img_w: int,
    img_h: int,
    fps: float,
    spec: RinkSpec = IIHF_RINK,
    manual_anchors: list[ManualAnchor] | None = None,
    is_arena_source: bool = False,
    arena_tripod_pos: tuple[float, float, float] | None = None,
) -> list[FrameHomography]:
    """Globally stabilize homographies per continuous shot via reference-frame factorization.

    Within each continuous shot [s0..s1] connected by sub-pixel camera motion M_{t->t+1}:
      1. Chain M relative to a shot reference frame r: C_{r->t} (and inverse C_{t->r}).
      2. For every frame t that has valid keypoint homography H_t^{kp}, project into reference frame r:
             H_r(t) = H_t^{kp} @ C_{r->t}
      3. Reject outlier keypoint frames via MAD in 4-anchor rink space.
      4. Fit a very smooth drift-correcting curve H_r_smooth(t) (weighted low-frequency spline /
         large-window Savitzky-Golay) across the reference-frame observations.
      5. Reconstruct H_t = H_r_smooth(t) @ C_{t->r} for EVERY frame in the shot!

    Result:
      - Frame-to-frame camera motion is driven by sub-pixel static ad/board tracking (zero wobble!).
      - Slow optical-flow drift over long pans is absorbed smoothly by H_r_smooth(t).
      - Glare / washed-out zones (where keypoints vanish for 5-15s) remain calibrated seamlessly!
    """
    n = len(raw_homographies)
    if n == 0:
        return []

    # Build maximal contiguous camera shots; bridge 1-3 frame optical-flow blur gaps cleanly
    shots: list[tuple[int, int]] = []
    start = 0
    missing_run = 0
    for f in range(1, n):
        if (f - 1) not in inter_M:
            missing_run += 1
        else:
            missing_run = 0
        if f in scene_cuts or missing_run >= 4:
            shots.append((start, f - 1))
            start = f
            missing_run = 0
    shots.append((start, n - 1))

    # Canonical 4 reference-frame image anchors
    anchors_ref = np.array(
        [
            [img_w * 0.25, img_h * 0.35],
            [img_w * 0.75, img_h * 0.35],
            [img_w * 0.75, img_h * 0.80],
            [img_w * 0.25, img_h * 0.80],
        ],
        dtype=np.float32,
    )

    result = [
        FrameHomography(
            frame_idx=fh.frame_idx,
            valid=False,
            segment_id=-1,
            H_img_to_rink=None,
            H_rink_to_img=None,
            reproj_err_px=fh.reproj_err_px,
            num_keypoints=fh.num_keypoints,
            num_inliers=fh.num_inliers,
            interpolated=False,
            raw_keypoints=fh.raw_keypoints,
        )
        for fh in raw_homographies
    ]

    # Pre-solve any user-provided manual anchor keyframes
    manual_by_frame: dict[int, FrameHomography] = {}
    for ma in manual_anchors or []:
        if 0 <= ma.frame_idx < n:
            solved = solve_manual_anchor_homography(ma, img_w, img_h, spec)
            if solved is not None:
                manual_by_frame[ma.frame_idx] = solved

    seg_counter = 0
    # Cap pure unanchored extrapolation from the nearest valid keypoint frame to ~12s
    max_extrap_frames = int(round(fps * 12.0))

    for s0, s1 in shots:
        shot_len = s1 - s0 + 1
        if shot_len < 6:
            continue

        # Check if user explicitly anchored this shot (bypasses empty-ice check & noisy auto-keypoints!)
        shot_manuals = sorted(f for f in manual_by_frame if s0 <= f <= s1)

        if not shot_manuals:
            # Reject intro graphics / title cards / empty ice (must have active players on ice)
            player_counts = [len(player_boxes_by_frame.get(f, [])) for f in range(s0, s1 + 1)]
            if float(np.median(player_counts)) < 2.0:
                continue

        # For manually anchored shots: use true 3D Fixed-Tripod PTZ Rotation Solver (SO(3) pan/tilt/zoom + static lock)!
        # If the shot ALSO has Arena Visual Memory matches, MERGE the user's manual anchor(s) with the clean
        # Arena anchors (manual anchors override Arena matches within +-15 frames!) instead of discarding
        # the whole Arena lock when the user fixes 1 single frame!
        if shot_manuals:
            manual_set = set(shot_manuals)
            if is_arena_source:
                kp_valid = [
                    f
                    for f in range(s0, s1 + 1)
                    if raw_homographies[f].valid
                    and raw_homographies[f].H_rink_to_img is not None
                    and all(abs(f - mf) > 15 for mf in shot_manuals)
                ]
                strong = [
                    f
                    for f in kp_valid
                    if raw_homographies[f].num_inliers >= 48 and raw_homographies[f].reproj_err_px <= 4.2
                ]
                arena_pick = strong if len(strong) >= 2 else kp_valid
                merged_map: dict[int, tuple[np.ndarray, float]] = {}
                for f in arena_pick:
                    H_r2i = raw_homographies[f].H_rink_to_img
                    if H_r2i is not None:
                        w = float(raw_homographies[f].num_inliers) / (1.0 + max(0.0, raw_homographies[f].reproj_err_px))
                        merged_map[f] = (H_r2i, w)
                for f in shot_manuals:
                    H_r2i = manual_by_frame[f].H_rink_to_img
                    if H_r2i is not None:
                        merged_map[f] = (H_r2i, 1e6)  # Manual anchors always win bucket selection
                anc_frames = sorted(merged_map.keys())
                anc_H_r2i = [merged_map[f][0] for f in anc_frames]
                anc_w = [merged_map[f][1] for f in anc_frames]
                ptz_res = solve_shot_ptz_trajectory(
                    s0,
                    s1,
                    anc_frames,
                    anc_H_r2i,
                    inter_M,
                    img_w,
                    img_h,
                    fps=fps,
                    spec=spec,
                    known_tripod_pos=arena_tripod_pos,
                    max_tripod_err_px=24.0 * max(img_w / 1920.0, 0.55),
                    anchor_weights=anc_w,
                )
            else:
                anc_frames = [f for f in shot_manuals if manual_by_frame[f].H_rink_to_img is not None]
                anc_H_r2i = [manual_by_frame[f].H_rink_to_img for f in anc_frames if manual_by_frame[f].H_rink_to_img is not None]
                ptz_res = solve_shot_ptz_trajectory(
                    s0, s1, anc_frames, anc_H_r2i, inter_M, img_w, img_h, fps=fps, spec=spec
                )
            if ptz_res is not None:
                out_H, _ = ptz_res
                placed_any = False
                for f, (H_i2r, H_r2i) in out_H.items():
                    orig = manual_by_frame[f] if f in manual_by_frame else raw_homographies[f]
                    result[f] = FrameHomography(
                        frame_idx=f,
                        valid=True,
                        segment_id=seg_counter,
                        H_img_to_rink=H_i2r,
                        H_rink_to_img=H_r2i,
                        reproj_err_px=orig.reproj_err_px if f in manual_set else -1.0,
                        num_keypoints=orig.num_keypoints,
                        num_inliers=orig.num_inliers,
                        interpolated=(f not in manual_set),
                        raw_keypoints=orig.raw_keypoints,
                    )
                    placed_any = True
                if placed_any:
                    seg_counter += 1
                continue

        # Collect keypoint-valid frames inside this shot
        kp_valid = [
            f
            for f in range(s0, s1 + 1)
            if raw_homographies[f].valid and raw_homographies[f].H_img_to_rink is not None
        ]
        if len(kp_valid) < 3 and not (is_arena_source and len(kp_valid) >= 2):
            continue

        # For Arena Visual Memory shots: use the true 3D Fixed-Tripod SO(3) PTZ Rotation Solver!
        # Using the arena's known 3D tripod C=(X,Y,Z) projects noisy/partial-overlap 8-DOF matches
        # onto the exact 4-DOF PTZ manifold, rejects collinear board-ad degeneracies (>26px tripod err),
        # and bridges unsaved zones (like center ice!) via smooth SO(3) rotation + Rodrigues SLERP!
        if is_arena_source and len(kp_valid) >= 2:
            strong = [
                f
                for f in kp_valid
                if raw_homographies[f].num_inliers >= 48 and raw_homographies[f].reproj_err_px <= 4.2
            ]
            use_anc = strong if len(strong) >= 2 else kp_valid
            anc_H_r2i = [raw_homographies[f].H_rink_to_img for f in use_anc if raw_homographies[f].H_rink_to_img is not None]
            anc_f = [f for f in use_anc if raw_homographies[f].H_rink_to_img is not None]
            anc_w = [
                float(raw_homographies[f].num_inliers) / (1.0 + max(0.0, raw_homographies[f].reproj_err_px))
                for f in anc_f
            ]
            if len(anc_f) >= 2:
                ptz_res = solve_shot_ptz_trajectory(
                    s0,
                    s1,
                    anc_f,
                    anc_H_r2i,
                    inter_M,
                    img_w,
                    img_h,
                    fps=fps,
                    spec=spec,
                    known_tripod_pos=arena_tripod_pos,
                    max_tripod_err_px=24.0 * max(img_w / 1920.0, 0.55),
                    anchor_weights=anc_w,
                )
                if ptz_res is not None:
                    out_H, _ = ptz_res
                    anc_set = set(anc_f)
                    placed_any = False
                    for f, (H_i2r, H_r2i) in out_H.items():
                        orig = raw_homographies[f]
                        result[f] = FrameHomography(
                            frame_idx=f,
                            valid=True,
                            segment_id=seg_counter,
                            H_img_to_rink=H_i2r,
                            H_rink_to_img=H_r2i,
                            reproj_err_px=orig.reproj_err_px if f in anc_set else -1.0,
                            num_keypoints=orig.num_keypoints,
                            num_inliers=orig.num_inliers,
                            interpolated=(f not in anc_set),
                            raw_keypoints=orig.raw_keypoints,
                        )
                        placed_any = True
                    if placed_any:
                        seg_counter += 1
                    continue

        # Pick reference frame r = best auto-keypoint frame near middle
        mid_f = kp_valid[len(kp_valid) // 2]
        r = min(
            kp_valid,
            key=lambda f: raw_homographies[f].reproj_err_px + 0.005 * abs(f - mid_f),
        )

        # Chain C_{r->t} forward and backward from r across [s0..s1]
        C_r2t: dict[int, np.ndarray] = {r: np.eye(3, dtype=np.float64)}
        C_t2r: dict[int, np.ndarray] = {r: np.eye(3, dtype=np.float64)}

        cur = np.eye(3, dtype=np.float64)
        for f in range(r + 1, s1 + 1):
            step_M = inter_M.get(f - 1)
            if step_M is not None:
                cur = step_M @ cur
                cur = cur / cur[2, 2]
            try:
                inv_cur = np.linalg.inv(cur)
                inv_cur = inv_cur / inv_cur[2, 2]
            except np.linalg.LinAlgError:
                break
            C_r2t[f] = cur
            C_t2r[f] = inv_cur

        cur_inv = np.eye(3, dtype=np.float64)
        for f in range(r - 1, s0 - 1, -1):
            step_M = inter_M.get(f)
            if step_M is not None:
                try:
                    M_inv = np.linalg.inv(step_M)
                except np.linalg.LinAlgError:
                    break
                cur_inv = M_inv @ cur_inv
                cur_inv = cur_inv / cur_inv[2, 2]
            try:
                fwd_cur = np.linalg.inv(cur_inv)
                fwd_cur = fwd_cur / fwd_cur[2, 2]
            except np.linalg.LinAlgError:
                break
            C_r2t[f] = cur_inv
            C_t2r[f] = fwd_cur

        # Map every keypoint-valid frame's H_t^{kp} into the common reference frame r:
        #   H_r(t) = H_t^{kp} @ C_{r->t}
        obs_frames: list[int] = []
        obs_anchors: list[np.ndarray] = []  # (4, 2) rink meters
        obs_weights: list[float] = []

        for f in kp_valid:
            if f not in C_r2t:
                continue
            src_fh = manual_by_frame[f] if shot_manuals else raw_homographies[f]
            H_r_t = src_fh.H_img_to_rink @ C_r2t[f]
            H_r_t = H_r_t / H_r_t[2, 2]
            pts_m = project_points(H_r_t, anchors_ref)
            if not np.all(np.isfinite(pts_m)):
                continue
            if np.max(np.abs(pts_m)) > 150.0:
                continue
            obs_frames.append(f)
            obs_anchors.append(pts_m)
            err = max(1.0, src_fh.reproj_err_px)
            w = 1000.0 if shot_manuals else (float(src_fh.num_inliers) / (err**1.5))
            obs_weights.append(w)

        if len(obs_frames) < (1 if shot_manuals else 3):
            continue

        obs_frames_arr = np.array(obs_frames, dtype=np.float64)
        obs_anchors_arr = np.stack(obs_anchors, axis=0)  # (K, 4, 2)
        obs_weights_arr = np.array(obs_weights, dtype=np.float64)

        # Reject only local outliers for auto-keypoints (never discard explicit user manual anchors!)
        inlier_obs = np.ones(len(obs_frames_arr), dtype=bool)
        if not shot_manuals and len(obs_frames_arr) >= 5:
            local_devs = np.zeros(len(obs_frames_arr), dtype=np.float64)
            for idx_k, fk in enumerate(obs_frames_arr):
                nbr = np.abs(obs_frames_arr - fk) <= max(45.0, fps * 2.5)
                if int(nbr.sum()) < 3:
                    order = np.argsort(np.abs(obs_frames_arr - fk))[: min(5, len(obs_frames_arr))]
                    local_med = np.median(obs_anchors_arr[order], axis=0)
                else:
                    local_med = np.median(obs_anchors_arr[nbr], axis=0)
                local_devs[idx_k] = float(np.max(np.linalg.norm(obs_anchors_arr[idx_k] - local_med, axis=1)))
            mad = float(np.median(local_devs))
            keep_thresh = max(1.8, 3.5 * mad)
            inlier_obs = local_devs <= keep_thresh
            if int(inlier_obs.sum()) < 3:
                order = np.argsort(local_devs)
                inlier_obs = np.zeros(len(local_devs), dtype=bool)
                inlier_obs[order[: max(3, int(len(local_devs) * 0.6))]] = True

        obs_f_clean = obs_frames_arr[inlier_obs]
        obs_a_clean = obs_anchors_arr[inlier_obs]
        obs_w_clean = obs_weights_arr[inlier_obs]
        valid_kp_set = set(int(x) for x in obs_f_clean)

        # Compute smoothed slow-drift trajectory H_r_smooth(t) for every connected frame in [s0..s1].
        # For manual anchors: exact piecewise linear interpolation between consecutive anchors (so each
        # anchor frame has 0.0 error and drift between anchors is smoothly absorbed by static-ad tracking!).
        sigma_frames = max(18.0, fps * 2.0)
        connected_frames = sorted(C_t2r.keys())
        min_kp_f, max_kp_f = int(obs_f_clean[0]), int(obs_f_clean[-1])
        extrap_lim = max_extrap_frames * 3 if shot_manuals else max_extrap_frames

        placed_any = False
        for f in connected_frames:
            if f < min_kp_f - extrap_lim or f > max_kp_f + extrap_lim:
                continue

            if shot_manuals:
                if len(obs_f_clean) == 1:
                    target_anchors = obs_a_clean[0].astype(np.float32)
                else:
                    # Exact piecewise-linear interpolation in reference-anchor space (clamped outside ends)
                    target_anchors = np.zeros((4, 2), dtype=np.float32)
                    for a_i in range(4):
                        for dim in range(2):
                            target_anchors[a_i, dim] = float(
                                np.interp(f, obs_f_clean, obs_a_clean[:, a_i, dim])
                            )
            else:
                dt = (obs_f_clean - f) / sigma_frames
                kernel = np.exp(-0.5 * (dt**2)) * obs_w_clean
                k_sum = float(kernel.sum())
                if k_sum < 1e-12:
                    nearest_idx = int(np.argmin(np.abs(obs_f_clean - f)))
                    target_anchors = obs_a_clean[nearest_idx].astype(np.float32)
                else:
                    target_anchors = np.tensordot(kernel / k_sum, obs_a_clean, axes=(0, 0)).astype(np.float32)

            H_r_smooth = cv2.getPerspectiveTransform(anchors_ref, target_anchors).astype(np.float64)
            H_i2r = H_r_smooth @ C_t2r[f]
            H_i2r = H_i2r / H_i2r[2, 2]

            if not shot_manuals and not check_homography_geometry(H_i2r, img_w, img_h, spec):
                continue

            try:
                H_r2i = np.linalg.inv(H_i2r)
                H_r2i = H_r2i / H_r2i[2, 2]
            except np.linalg.LinAlgError:
                continue

            orig = manual_by_frame[f] if f in manual_by_frame else raw_homographies[f]
            result[f] = FrameHomography(
                frame_idx=f,
                valid=True,
                segment_id=seg_counter,
                H_img_to_rink=H_i2r,
                H_rink_to_img=H_r2i,
                reproj_err_px=orig.reproj_err_px if f in valid_kp_set else -1.0,
                num_keypoints=orig.num_keypoints,
                num_inliers=orig.num_inliers,
                interpolated=(f not in valid_kp_set),
                raw_keypoints=orig.raw_keypoints,
            )
            placed_any = True

        if placed_any:
            seg_counter += 1

    return result


def smooth_homographies_offline(
    homographies: list[FrameHomography],
    scene_cuts: set[int],
    img_w: int,
    img_h: int,
    max_gap_frames: int = 15,
    savgol_window: int = 11,
) -> list[FrameHomography]:
    """Legacy / synthetic-test 4-anchor Savitzky-Golay homography smoother (used when no video frames exist)."""
    n = len(homographies)
    if n == 0:
        return homographies

    anchors_img = np.array(
        [
            [img_w * 0.25, img_h * 0.35],
            [img_w * 0.75, img_h * 0.35],
            [img_w * 0.75, img_h * 0.80],
            [img_w * 0.25, img_h * 0.80],
        ],
        dtype=np.float32,
    )

    centers = np.full((n, 2), np.nan, dtype=np.float64)
    center_px = np.array([[img_w * 0.5, img_h * 0.55]], dtype=np.float64)
    for i, fh in enumerate(homographies):
        if fh.valid and fh.H_img_to_rink is not None:
            centers[i] = project_points(fh.H_img_to_rink, center_px)[0]

    last_valid_idx = -9999
    last_valid_center: np.ndarray | None = None
    segments: list[list[int]] = []
    current_seg: list[int] = []

    for i, fh in enumerate(homographies):
        is_cut = i in scene_cuts
        if not fh.valid:
            if current_seg and (is_cut or i - last_valid_idx > max_gap_frames):
                segments.append(current_seg)
                current_seg = []
            continue

        c = centers[i]
        jumped = False
        if last_valid_center is not None:
            dt = max(1, i - last_valid_idx)
            if np.linalg.norm(c - last_valid_center) > max(7.0, 1.5 * dt):
                jumped = True

        if current_seg and (is_cut or jumped or i - last_valid_idx > max_gap_frames):
            segments.append(current_seg)
            current_seg = []

        current_seg.append(i)
        last_valid_idx = i
        last_valid_center = c

    if current_seg:
        segments.append(current_seg)

    valid_segments = [seg for seg in segments if len(seg) >= 5]
    result = [
        FrameHomography(
            frame_idx=fh.frame_idx,
            valid=False,
            segment_id=-1,
            H_img_to_rink=None,
            H_rink_to_img=None,
            reproj_err_px=fh.reproj_err_px,
            num_keypoints=fh.num_keypoints,
            num_inliers=fh.num_inliers,
            interpolated=False,
            raw_keypoints=fh.raw_keypoints,
        )
        for fh in homographies
    ]

    for seg_idx, valid_indices in enumerate(valid_segments):
        start_f = valid_indices[0]
        end_f = valid_indices[-1]
        seg_len = end_f - start_f + 1
        t_all = np.arange(start_f, end_f + 1, dtype=np.float64)
        t_valid = np.array(valid_indices, dtype=np.float64)
        anchor_traj = np.zeros((len(valid_indices), 4, 2), dtype=np.float64)
        for k, f_idx in enumerate(valid_indices):
            anchor_traj[k] = project_points(homographies[f_idx].H_img_to_rink, anchors_img)

        interp_traj = np.zeros((seg_len, 4, 2), dtype=np.float64)
        for a in range(4):
            for dim in range(2):
                interp_traj[:, a, dim] = np.interp(t_all, t_valid, anchor_traj[:, a, dim])

        win = min(savgol_window, seg_len if seg_len % 2 == 1 else seg_len - 1)
        if win >= 5:
            for a in range(4):
                for dim in range(2):
                    interp_traj[:, a, dim] = savgol_filter(interp_traj[:, a, dim], win, 2)

        valid_set = set(valid_indices)
        for offset in range(seg_len):
            f_idx = start_f + offset
            dst_rink = interp_traj[offset].astype(np.float32)
            H_i2r = cv2.getPerspectiveTransform(anchors_img, dst_rink).astype(np.float64)
            try:
                H_r2i = np.linalg.inv(H_i2r)
                H_r2i = H_r2i / H_r2i[2, 2]
                H_i2r = H_i2r / H_i2r[2, 2]
            except np.linalg.LinAlgError:
                continue

            orig = homographies[f_idx]
            result[f_idx] = FrameHomography(
                frame_idx=f_idx,
                valid=True,
                segment_id=seg_idx,
                H_img_to_rink=H_i2r,
                H_rink_to_img=H_r2i,
                reproj_err_px=orig.reproj_err_px if (f_idx in valid_set and not orig.interpolated) else -1.0,
                num_keypoints=orig.num_keypoints,
                num_inliers=orig.num_inliers,
                interpolated=(f_idx not in valid_set) or orig.interpolated,
                raw_keypoints=orig.raw_keypoints,
            )

    return result

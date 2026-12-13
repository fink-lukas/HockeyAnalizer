"""Per-frame rink keypoint homography estimation, broadcast cut filtering, and offline smoothing."""

from __future__ import annotations

from dataclasses import dataclass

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
    hom = (np.hstack([pts, ones]) @ H.T)
    z = np.where(np.abs(hom[:, 2:3]) < 1e-9, 1e-9, hom[:, 2:3])
    out = hom[:, :2] / z
    return out[0] if single else out


def _is_well_conditioned(
    rink_pts: np.ndarray,
    img_pts: np.ndarray,
    H_img_to_rink: np.ndarray,
    img_w: int,
    img_h: int,
    spec: RinkSpec = IIHF_RINK,
) -> bool:
    """Reject degenerate, mirror-flipped, or non-broadcast close-up homographies."""
    # Need spatial spread on the rink (avoid collinear points like a single line)
    x_span = float(np.ptp(rink_pts[:, 0]))
    y_span = float(np.ptp(rink_pts[:, 1]))
    if x_span < 3.5 or y_span < 3.5:
        return False

    # Check condition number of covariance to avoid near-collinear point sets
    centered = rink_pts - rink_pts.mean(axis=0)
    svals = np.linalg.svd(centered, compute_uv=False)
    if svals[1] < 1.2:
        return False

    # Check orientation & skew via Jacobian at image center:
    # Standard broadcast cam looks across the rink from near side -> far side:
    #   +x_img moves primarily along +x_rink (length), +y_img primarily along +y_rink (width).
    # Rejects 180-deg flips, mirror flips, AND 90-deg skewed/mis-indexed end-zone fits.
    cx, cy = img_w * 0.5, img_h * 0.55
    p0 = project_points(H_img_to_rink, np.array([[cx, cy], [cx + 20.0, cy], [cx, cy + 20.0]]))
    dx = p0[1] - p0[0]
    dy = p0[2] - p0[0]
    det = dx[0] * dy[1] - dx[1] * dy[0]
    if det <= 0.0 or dx[0] <= 0.0 or dy[1] <= 0.0:
        return False
    if abs(dx[1]) > 0.85 * dx[0] or abs(dy[0]) > 1.35 * dy[1]:
        return False
    norm_dx = float(np.linalg.norm(dx))
    norm_dy = float(np.linalg.norm(dy))
    if norm_dx < 1e-6 or norm_dy < 1e-6:
        return False
    cos_angle = abs(float(np.dot(dx, dy)) / (norm_dx * norm_dy))
    if cos_angle > 0.72:
        return False

    # Image center must map reasonably close to the rink
    if not (-10.0 <= p0[0, 0] <= spec.length_m + 10.0 and -10.0 <= p0[0, 1] <= spec.width_m + 10.0):
        return False

    # Check plausible pixel-to-meter scale at image center (0.005 .. 0.12 m/px)
    scale_x = float(np.linalg.norm(dx)) / 20.0
    scale_y = float(np.linalg.norm(dy)) / 20.0
    if not (0.004 <= scale_x <= 0.15 and 0.004 <= scale_y <= 0.25):
        return False

    # Check image-space spread of detected keypoints (reject tight zoom close-ups)
    if float(np.ptp(img_pts[:, 0])) < img_w * 0.15 or float(np.ptp(img_pts[:, 1])) < img_h * 0.12:
        return False

    return True


def estimate_frame_homography(
    frame_idx: int,
    keypoints_xyc: np.ndarray | None,
    img_w: int,
    img_h: int,
    conf_thresh: float = 0.45,
    max_reproj_px_1080: float = 22.0,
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

    # Solve rink_m -> img_px so RANSAC threshold is in isotropic image pixels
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

    # Refine with weighted least-squares (cv2.LMEDS/0) on inliers
    H_r2i_ref, _ = cv2.findHomography(rink_pts[inliers], img_pts[inliers], method=0)
    if H_r2i_ref is not None:
        H_r2i = H_r2i_ref

    proj_px = project_points(H_r2i, rink_pts[inliers])
    errs = np.linalg.norm(proj_px - img_pts[inliers], axis=1)
    med_err = float(np.median(errs))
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


def propagate_homographies_with_optical_flow(
    homographies: list[FrameHomography],
    video_path,
    scene_cuts: set[int],
    max_frames: int | None = None,
    max_prop_steps: int = 45,
) -> list[FrameHomography]:
    """Propagate valid homographies across uncalibrated frames within the same shot using LK optical flow.

    Uses RANSAC homography on tracked background corners between consecutive frames so fast broadcast pans
    or momentary keypoint dropouts stay locked to the ice.
    """
    n = len(homographies)
    if n == 0 or not any(fh.valid for fh in homographies):
        return homographies

    # Compute inter-frame image-to-image homographies H_{t -> t+1} only around gaps that need bridging
    need_flow: set[int] = set()
    for i, fh in enumerate(homographies):
        if fh.valid:
            continue
        # Check if within max_prop_steps of a valid frame without crossing a scene cut
        found_left = False
        for d in range(1, max_prop_steps + 1):
            j = i - d
            if j < 0 or (j + 1) in scene_cuts:
                break
            if homographies[j].valid:
                found_left = True
                for k in range(j, i):
                    need_flow.add(k)
                break
        if not found_left:
            for d in range(1, max_prop_steps + 1):
                j = i + d
                if j >= n or j in scene_cuts:
                    break
                if homographies[j].valid:
                    for k in range(i, j):
                        need_flow.add(k)
                    break

    if not need_flow:
        return homographies

    # Read needed frames sequentially (downscaled to 960w for fast & robust optical flow)
    cap = cv2.VideoCapture(str(video_path))
    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, 960.0 / max(img_w, 1))
    sw, sh = int(round(img_w * scale)), int(round(img_h * scale))
    S = np.diag([scale, scale, 1.0])
    S_inv = np.diag([1.0 / scale, 1.0 / scale, 1.0])

    inter_H: dict[int, np.ndarray] = {}  # k -> H mapping full-res frame k -> frame k+1
    prev_gray = None
    f_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or f_idx >= n or (max_frames is not None and f_idx >= max_frames):
            break
        need_this = (f_idx in need_flow) or ((f_idx - 1) in need_flow)
        if need_this:
            gray = cv2.cvtColor(cv2.resize(frame, (sw, sh)), cv2.COLOR_BGR2GRAY)
            if (f_idx - 1) in need_flow and prev_gray is not None and f_idx not in scene_cuts:
                pts0 = cv2.goodFeaturesToTrack(
                    prev_gray, maxCorners=350, qualityLevel=0.015, minDistance=14, blockSize=7
                )
                if pts0 is not None and len(pts0) >= 16:
                    pts1, st, _ = cv2.calcOpticalFlowPyrLK(
                        prev_gray, gray, pts0, None, winSize=(21, 21), maxLevel=3
                    )
                    if pts1 is not None and st is not None:
                        good = st.ravel() == 1
                        p0 = pts0[good].reshape(-1, 2)
                        p1 = pts1[good].reshape(-1, 2)
                        if len(p0) >= 20:
                            H_s, mask = cv2.findHomography(p0, p1, cv2.USAC_MAGSAC, 2.5)
                            if (
                                H_s is not None
                                and mask is not None
                                and int(mask.sum()) >= 18
                                and (float(mask.sum()) / len(p0)) >= 0.45
                            ):
                                H_full = S_inv @ H_s @ S
                                inter_H[f_idx - 1] = H_full / H_full[2, 2]
            prev_gray = gray
        else:
            prev_gray = None
        f_idx += 1
    cap.release()

    # Forward propagation from valid anchors
    fwd_H: dict[int, tuple[int, np.ndarray]] = {}  # frame -> (dist, H_img_to_rink)
    cur_H = None
    dist = 0
    for i in range(n):
        if i in scene_cuts:
            cur_H = None
        if homographies[i].valid and homographies[i].H_img_to_rink is not None:
            cur_H = homographies[i].H_img_to_rink
            dist = 0
        elif cur_H is not None and dist < max_prop_steps and (i - 1) in inter_H:
            try:
                H_step_inv = np.linalg.inv(inter_H[i - 1])
                cand = cur_H @ H_step_inv
                cand = cand / cand[2, 2]
                cur_H = cand
                dist += 1
                fwd_H[i] = (dist, cand)
            except np.linalg.LinAlgError:
                cur_H = None
        else:
            cur_H = None

    # Backward propagation from valid anchors
    bwd_H: dict[int, tuple[int, np.ndarray]] = {}
    cur_H = None
    dist = 0
    for i in range(n - 1, -1, -1):
        if (i + 1) in scene_cuts:
            cur_H = None
        if homographies[i].valid and homographies[i].H_img_to_rink is not None:
            cur_H = homographies[i].H_img_to_rink
            dist = 0
        elif cur_H is not None and dist < max_prop_steps and i in inter_H:
            cand = cur_H @ inter_H[i]
            cand = cand / cand[2, 2]
            cur_H = cand
            dist += 1
            bwd_H[i] = (dist, cand)
        else:
            cur_H = None

    # Merge propagated homographies (prefer closer anchor, or blend via 4-anchor interpolation when bracketed)
    anchors_img = np.array(
        [
            [img_w * 0.25, img_h * 0.35],
            [img_w * 0.75, img_h * 0.35],
            [img_w * 0.75, img_h * 0.80],
            [img_w * 0.25, img_h * 0.80],
        ],
        dtype=np.float32,
    )
    out = list(homographies)
    for i, fh in enumerate(homographies):
        if fh.valid:
            continue
        f_entry = fwd_H.get(i)
        b_entry = bwd_H.get(i)
        H_new = None
        if f_entry is not None and b_entry is not None:
            df, Hf = f_entry
            db, Hb = b_entry
            w_b = df / (df + db)
            pf = project_points(Hf, anchors_img)
            pb = project_points(Hb, anchors_img)
            # Only blend if both endpoints agree within 3.5m; else take closer anchor
            if float(np.max(np.linalg.norm(pf - pb, axis=1))) < 3.5:
                p_blend = ((1.0 - w_b) * pf + w_b * pb).astype(np.float32)
                H_new = cv2.getPerspectiveTransform(anchors_img, p_blend).astype(np.float64)
            else:
                H_new = Hf if df <= db else Hb
        elif f_entry is not None:
            H_new = f_entry[1]
        elif b_entry is not None:
            H_new = b_entry[1]

        if H_new is not None:
            try:
                H_r2i = np.linalg.inv(H_new)
                H_r2i = H_r2i / H_r2i[2, 2]
                H_new = H_new / H_new[2, 2]
                # Validate propagated homography orientation & bounds so drift never produces garbage
                p0 = project_points(H_new, np.array([[img_w * 0.5, img_h * 0.55], [img_w * 0.5 + 20.0, img_h * 0.55], [img_w * 0.5, img_h * 0.55 + 20.0]]))
                dx = p0[1] - p0[0]
                dy = p0[2] - p0[0]
                det = dx[0] * dy[1] - dx[1] * dy[0]
                if (
                    det <= 0.0
                    or dx[0] <= 0.0
                    or dy[1] <= 0.0
                    or abs(dx[1]) > 0.85 * dx[0]
                    or abs(dy[0]) > 1.35 * dy[1]
                    or not (-10.0 <= p0[0, 0] <= 70.0 and -10.0 <= p0[0, 1] <= 40.0)
                ):
                    continue
                out[i] = FrameHomography(
                    frame_idx=i,
                    valid=True,
                    segment_id=-1,
                    H_img_to_rink=H_new,
                    H_rink_to_img=H_r2i,
                    reproj_err_px=-1.0,
                    num_keypoints=fh.num_keypoints,
                    num_inliers=fh.num_inliers,
                    interpolated=True,
                    raw_keypoints=fh.raw_keypoints,
                )
            except np.linalg.LinAlgError:
                pass
    return out


def smooth_homographies_offline(
    homographies: list[FrameHomography],
    scene_cuts: set[int],
    img_w: int,
    img_h: int,
    max_gap_frames: int = 15,
    savgol_window: int = 11,
) -> list[FrameHomography]:
    """Offline temporal interpolation & bidirectional Savitzky-Golay smoothing via 4 canonical image anchors.

    By projecting 4 fixed image-space anchor points into 2D rink meters, smoothing those 4 trajectories
    independently within each continuous broadcast camera segment, and reconstructing H(t) via exact
    4-point perspective transform, every output homography is guaranteed projectively valid and jitter-free.
    """
    n = len(homographies)
    if n == 0:
        return homographies

    # Four canonical anchor points in the middle/lower broadcast frame (always on the ice)
    anchors_img = np.array(
        [
            [img_w * 0.25, img_h * 0.35],
            [img_w * 0.75, img_h * 0.35],
            [img_w * 0.75, img_h * 0.80],
            [img_w * 0.25, img_h * 0.80],
        ],
        dtype=np.float32,
    )

    # First, reject isolated single-frame camera jumps (> 6m center jump relative to neighbors)
    centers = np.full((n, 2), np.nan, dtype=np.float64)
    center_px = np.array([[img_w * 0.5, img_h * 0.55]], dtype=np.float64)
    for i, fh in enumerate(homographies):
        if fh.valid and fh.H_img_to_rink is not None:
            centers[i] = project_points(fh.H_img_to_rink, center_px)[0]

    # Segment contiguous main-cam shots: split on detected visual scene cuts, large jumps, or long invalid gaps
    seg_id = 0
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
            # Broadcast pan speed is at most ~1.2m per frame; > 8m jump implies a camera cut or bad fit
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

    # Drop tiny stray segments (< 5 valid frames — usually spurious detections during replays/closeups)
    valid_segments = [seg for seg in segments if len(seg) >= 5]

    # Mark all frames invalid first; then reconstruct smoothed/interpolated homographies per segment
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

        # Gather anchor projections at valid frames
        t_valid = np.array(valid_indices, dtype=np.float64)
        anchor_traj = np.zeros((len(valid_indices), 4, 2), dtype=np.float64)
        for k, f_idx in enumerate(valid_indices):
            anchor_traj[k] = project_points(homographies[f_idx].H_img_to_rink, anchors_img)

        # Interpolate across short missing gaps within the segment
        interp_traj = np.zeros((seg_len, 4, 2), dtype=np.float64)
        for a in range(4):
            for dim in range(2):
                interp_traj[:, a, dim] = np.interp(t_all, t_valid, anchor_traj[:, a, dim])

        # Smooth with Savitzky-Golay (odd window <= seg_len)
        win = min(savgol_window, seg_len if seg_len % 2 == 1 else seg_len - 1)
        if win >= 5:
            poly = 2 if win >= 5 else 1
            for a in range(4):
                for dim in range(2):
                    interp_traj[:, a, dim] = savgol_filter(interp_traj[:, a, dim], win, poly)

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


def detect_scene_cuts(
    frames_bgr_iter_fn,
    hist_threshold: float = 0.36,
    l1_threshold: float = 24.0,
) -> set[int]:
    """Combined spatial-L1 + HSV histogram broadcast scene-cut detector.

    Spatial L1 catches hard angle cuts between two mostly-white-ice cameras (e.g. main cam <-> behind-net)
    that global color histograms alone often miss.
    """
    cuts: set[int] = set()
    prev_hist = None
    prev_gray = None
    for idx, frame in frames_bgr_iter_fn():
        small = cv2.resize(frame, (160, 90))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev_hist is not None and prev_gray is not None:
            h_diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            l1_diff = float(np.mean(np.abs(gray - prev_gray)))
            if h_diff > hist_threshold or l1_diff > l1_threshold:
                cuts.add(idx)
        prev_hist = hist
        prev_gray = gray
    return cuts

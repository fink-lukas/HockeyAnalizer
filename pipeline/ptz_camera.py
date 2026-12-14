"""3D Fixed-Tripod PTZ Camera Calibration & Mixed Point + Line Homography Solver.

Models a broadcast hockey camera mounted at ONE fixed 3D arena position C = (X_c, Y_c, Z_c)
(meters, with ice plane z = 0) that rotates (pan, tilt, roll) and zooms (focal length f) across frames.

Why this beats unconstrained 8-DOF per-frame homographies:
  1. Solving C = (X_c, Y_c, Z_c) across 1–3 calibrated views recovers the exact 3D camera booth
     location relative to the IIHF rink — no multi-angle arena photos needed!
  2. Once C is locked in an Arena Profile, every frame only has 3–4 physical degrees of freedom
     (pan, tilt, roll, zoom) instead of 8 arbitrary projective parameters — eliminating impossible
     perspective skew/stretch even under heavy glare or sparse landmarks.
  3. Supports BOTH point correspondences AND drawn rink lines (blue/red/goal/boards), allowing
     accurate calibration even when players or glare obscure faceoff dots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from pipeline.rink_template import IIHF_RINK, RinkSpec

# Official IIHF rink line equations: a*x + b*y + c = 0 (normalized so a^2 + b^2 = 1)
# Each line can be drawn anywhere on the video without needing to see its board intersection!
IIHF_LINE_EQUATIONS: dict[str, tuple[float, float, float]] = {
    "left_goal": (1.0, 0.0, -IIHF_RINK.goal_line_m),  # x = 4.0
    "left_blue": (1.0, 0.0, -IIHF_RINK.blue_line_m),  # x = 22.86
    "center_red": (1.0, 0.0, -IIHF_RINK.length_m / 2.0),  # x = 30.0
    "right_blue": (1.0, 0.0, -(IIHF_RINK.length_m - IIHF_RINK.blue_line_m)),  # x = 37.14
    "right_goal": (1.0, 0.0, -(IIHF_RINK.length_m - IIHF_RINK.goal_line_m)),  # x = 56.0
    "far_boards": (0.0, 1.0, 0.0),  # y = 0.0
    "near_boards": (0.0, 1.0, -IIHF_RINK.width_m),  # y = 30.0
}


@dataclass
class LineCorrespondence:
    line_id: str  # key in IIHF_LINE_EQUATIONS
    img_x1: float
    img_y1: float
    img_x2: float
    img_y2: float


@dataclass
class TripodCameraModel:
    """Fixed 3D camera tripod position in arena meters (z > 0 above ice)."""

    position_m: tuple[float, float, float]  # (X_c, Y_c, Z_c)
    img_w: int
    img_h: int


@dataclass
class PTZPose:
    pan_rad: float
    tilt_rad: float
    roll_rad: float
    focal_px: float
    H_rink_to_img: np.ndarray  # (3, 3) exact planar z=0 homography induced by this 3D pose
    H_img_to_rink: np.ndarray  # (3, 3)


def _rotation_from_pan_tilt_roll(pan: float, tilt: float, roll: float) -> np.ndarray:
    """Build world-to-camera rotation matrix R (OpenCV convention: +x right, +y down, +z forward).

    At pan=0, tilt=0, roll=0: camera sits at Y_c > 30 looking straight along -Y toward far boards:
      cam_x = +world_x, cam_y = -world_z, cam_z = -world_y.
    Pan rotates around world Z (left/right across the rink); tilt pitches down toward the ice.
    """
    # Base alignment: world (x, y, z) -> camera looking toward -y with +z up
    R_base = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    cp, sp = math.cos(pan), math.sin(pan)
    R_pan = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    ct, st = math.cos(tilt), math.sin(tilt)
    R_tilt = np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]], dtype=np.float64)

    cr, sr = math.cos(roll), math.sin(roll)
    R_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    return R_roll @ R_tilt @ R_base @ R_pan


def homography_from_ptz(
    camera_pos: np.ndarray,
    pan: float,
    tilt: float,
    roll: float,
    focal_px: float,
    img_w: int,
    img_h: int,
) -> np.ndarray:
    """Compute the exact 3x3 rink (z=0) -> image homography induced by a 3D PTZ camera."""
    cx, cy = img_w * 0.5, img_h * 0.5
    K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    R = _rotation_from_pan_tilt_roll(pan, tilt, roll)
    t = -R @ np.asarray(camera_pos, dtype=np.float64)
    # Planar z=0 projection: P_z0 = K [r1, r2, t]
    H = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else 1.0)


def estimate_3d_tripod_from_homographies(
    homographies_r2i: list[np.ndarray],
    img_w: int,
    img_h: int,
    spec: RinkSpec = IIHF_RINK,
) -> tuple[TripodCameraModel, list[PTZPose], float]:
    """Jointly estimate ONE fixed 3D tripod position C=(X_c,Y_c,Z_c) and per-view (pan,tilt,roll,f)
    from 1 or more calibrated homographies!

    Uses virtual ice grid points visible inside each view so every view is evenly weighted in image pixels.
    """
    # Build visible rink-to-image test correspondences per view
    view_corrs: list[tuple[np.ndarray, np.ndarray]] = []
    gx = np.linspace(2.0, spec.length_m - 2.0, 18)
    gy = np.linspace(1.0, spec.width_m - 1.0, 10)
    grid_rink = np.array([[x, y] for x in gx for y in gy], dtype=np.float64)
    ones = np.ones((len(grid_rink), 1), dtype=np.float64)
    grid_h = np.hstack([grid_rink, ones])

    for H_r2i in homographies_r2i:
        p = grid_h @ H_r2i.T
        valid = p[:, 2] > 1e-6
        px = p[valid, :2] / p[valid, 2:3]
        in_frame = (
            (px[:, 0] >= img_w * 0.03)
            & (px[:, 0] <= img_w * 0.97)
            & (px[:, 1] >= img_h * 0.05)
            & (px[:, 1] <= img_h * 0.95)
        )
        if int(in_frame.sum()) >= 6:
            view_corrs.append((grid_rink[valid][in_frame], px[in_frame]))

    if not view_corrs:
        raise ValueError("No valid visible rink correspondences for 3D tripod estimation")

    n_views = len(view_corrs)
    # Initial guess: typical hockey arena main broadcast booth (allow wide bounds for corner/diagonal cams too!)
    x0 = [spec.length_m * 0.5, spec.width_m + 14.0, 11.0]
    lb = [-35.0, spec.width_m + 1.5, 3.0]
    ub = [spec.length_m + 35.0, spec.width_m + 65.0, 40.0]

    for r_pts, _ in view_corrs:
        # Point camera initially toward mean visible rink point
        mean_r = r_pts.mean(axis=0)
        dx = mean_r[0] - x0[0]
        dy = x0[1] - mean_r[1]
        pan0 = math.atan2(-dx, max(1.0, dy))
        tilt0 = math.atan2(x0[2], math.hypot(dx, dy))
        x0.extend([pan0, tilt0, 0.0, img_w * 1.05])
        lb.extend([-1.50, 0.03, -0.25, img_w * 0.30])
        ub.extend([1.50, 1.35, 0.25, img_w * 4.5])

    def residuals(params: np.ndarray) -> np.ndarray:
        C = params[:3]
        res_all = []
        for i, (r_pts, img_pts) in enumerate(view_corrs):
            pan, tilt, roll, f_px = params[3 + 4 * i : 3 + 4 * (i + 1)]
            H = homography_from_ptz(C, pan, tilt, roll, f_px, img_w, img_h)
            hom = np.hstack([r_pts, np.ones((len(r_pts), 1))]) @ H.T
            z = np.where(np.abs(hom[:, 2:3]) < 1e-6, 1e-6, hom[:, 2:3])
            pred = hom[:, :2] / z
            res_all.append((pred - img_pts).ravel())
        return np.concatenate(res_all)

    sol = least_squares(
        residuals,
        np.array(x0, dtype=np.float64),
        bounds=(np.array(lb, dtype=np.float64), np.array(ub, dtype=np.float64)),
        method="trf",
        loss="soft_l1",
        f_scale=4.0,
        max_nfev=400,
    )

    C_opt = sol.x[:3]
    poses: list[PTZPose] = []
    errs = []
    for i, (r_pts, img_pts) in enumerate(view_corrs):
        pan, tilt, roll, f_px = sol.x[3 + 4 * i : 3 + 4 * (i + 1)]
        H_r2i = homography_from_ptz(C_opt, pan, tilt, roll, f_px, img_w, img_h)
        H_i2r = np.linalg.inv(H_r2i)
        H_i2r = H_i2r / H_i2r[2, 2]
        hom = np.hstack([r_pts, np.ones((len(r_pts), 1))]) @ H_r2i.T
        pred = hom[:, :2] / hom[:, 2:3]
        errs.extend(np.linalg.norm(pred - img_pts, axis=1).tolist())
        poses.append(PTZPose(float(pan), float(tilt), float(roll), float(f_px), H_r2i, H_i2r))

    model = TripodCameraModel(
        position_m=(round(float(C_opt[0]), 2), round(float(C_opt[1]), 2), round(float(C_opt[2]), 2)),
        img_w=img_w,
        img_h=img_h,
    )
    med_err = round(float(np.median(errs)), 2) if errs else 0.0
    return model, poses, med_err


def fit_ptz_to_homography_with_err(
    tripod: TripodCameraModel,
    H_r2i_init: np.ndarray,
    spec: RinkSpec = IIHF_RINK,
    init_ptz: tuple[float, float, float, float] | None = None,
) -> tuple[PTZPose, float] | None:
    """Project any noisy 8-DOF homography onto the exact 4-DOF PTZ manifold of a known 3D tripod,
    also returning the median pixel discrepancy against the input homography on visible ice.
    """
    gx = np.linspace(2.0, spec.length_m - 2.0, 14)
    gy = np.linspace(1.0, spec.width_m - 1.0, 8)
    grid_rink = np.array([[x, y] for x in gx for y in gy], dtype=np.float64)
    hom = np.hstack([grid_rink, np.ones((len(grid_rink), 1))]) @ H_r2i_init.T
    valid = hom[:, 2] > 1e-6
    px = hom[valid, :2] / hom[valid, 2:3]
    in_frame = (
        (px[:, 0] >= 0)
        & (px[:, 0] <= tripod.img_w)
        & (px[:, 1] >= 0)
        & (px[:, 1] <= tripod.img_h)
    )
    if int(in_frame.sum()) < 6:
        return None
    r_pts = grid_rink[valid][in_frame]
    img_pts = px[in_frame]

    C = np.array(tripod.position_m, dtype=np.float64)
    lb = np.array([-1.50, 0.03, -0.25, tripod.img_w * 0.30])
    ub = np.array([1.50, 1.35, 0.25, tripod.img_w * 4.5])
    if init_ptz is not None:
        x0 = np.clip(np.array(init_ptz, dtype=np.float64), lb + 1e-4, ub - 1e-4)
        max_nfev = 65
    else:
        mean_r = r_pts.mean(axis=0)
        dx = mean_r[0] - C[0]
        dy = C[1] - mean_r[1]
        x0 = np.array([math.atan2(-dx, max(1.0, dy)), math.atan2(C[2], math.hypot(dx, dy)), 0.0, tripod.img_w * 1.05])
        max_nfev = 120

    def res(p):
        H = homography_from_ptz(C, p[0], p[1], p[2], p[3], tripod.img_w, tripod.img_h)
        h = np.hstack([r_pts, np.ones((len(r_pts), 1))]) @ H.T
        z = np.where(np.abs(h[:, 2:3]) < 1e-6, 1e-6, h[:, 2:3])
        return ((h[:, :2] / z) - img_pts).ravel()

    sol = least_squares(res, x0, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=4.0, max_nfev=max_nfev)
    pan, tilt, roll, f_px = sol.x
    H_r2i = homography_from_ptz(C, pan, tilt, roll, f_px, tripod.img_w, tripod.img_h)
    H_i2r = np.linalg.inv(H_r2i)
    H_i2r = H_i2r / H_i2r[2, 2]
    h_pred = np.hstack([r_pts, np.ones((len(r_pts), 1))]) @ H_r2i.T
    pred = h_pred[:, :2] / np.where(np.abs(h_pred[:, 2:3]) < 1e-6, 1e-6, h_pred[:, 2:3])
    med_err_px = float(np.median(np.linalg.norm(pred - img_pts, axis=1)))
    return PTZPose(float(pan), float(tilt), float(roll), float(f_px), H_r2i, H_i2r), med_err_px


def fit_ptz_to_homography(
    tripod: TripodCameraModel,
    H_r2i_init: np.ndarray,
    spec: RinkSpec = IIHF_RINK,
) -> PTZPose | None:
    """Project any noisy 8-DOF homography onto the exact 4-DOF PTZ manifold of a known 3D tripod!

    Eliminates impossible skew/stretch while preserving exact camera pan/tilt/zoom.
    """
    out = fit_ptz_to_homography_with_err(tripod, H_r2i_init, spec=spec)
    return out[0] if out is not None else None


def solve_mixed_points_and_lines(
    points: list[tuple[float, float, float, float]],  # (img_x, img_y, rink_x, rink_y)
    lines: list[LineCorrespondence],
    img_w: int,
    img_h: int,
) -> tuple[np.ndarray, np.ndarray, float, list[float]] | None:
    """Solve exact homography from ANY combination of >= 4 constraints (points + drawn rink lines!).

    - Every point contributes 2 constraints (x, y).
    - Every drawn rink line contributes 2 constraints (both endpoints must lie on the known IIHF line),
      PLUS pairs of intersecting drawn lines (e.g. Left Blue Line × Far Boards) automatically generate
      exact virtual corner points so you can initialize even with < 4 clicked dots!
    Returns: (H_img_to_rink, H_rink_to_img, median_err_px, per_point_errs_px)
    """
    init_img_pts = [[p[0], p[1]] for p in points]
    init_rink_pts = [[p[2], p[3]] for p in points]

    # Extract exact virtual intersection points from pairs of non-parallel drawn lines
    valid_lines = [ln for ln in lines if ln.line_id in IIHF_LINE_EQUATIONS]
    for i in range(len(valid_lines)):
        for j in range(i + 1, len(valid_lines)):
            la, lb_ln = valid_lines[i], valid_lines[j]
            a1, b1, c1 = IIHF_LINE_EQUATIONS[la.line_id]
            a2, b2, c2 = IIHF_LINE_EQUATIONS[lb_ln.line_id]
            det_r = a1 * b2 - a2 * b1
            if abs(det_r) < 0.5:
                continue  # parallel lines (e.g. left blue & right blue)
            # Rink intersection
            rx = (b1 * c2 - b2 * c1) / det_r
            ry = (c1 * a2 - c2 * a1) / det_r

            # Image line equations via cross product
            p1 = np.array([la.img_x1, la.img_y1, 1.0])
            p2 = np.array([la.img_x2, la.img_y2, 1.0])
            q1 = np.array([lb_ln.img_x1, lb_ln.img_y1, 1.0])
            q2 = np.array([lb_ln.img_x2, lb_ln.img_y2, 1.0])
            inter_img = np.cross(np.cross(p1, p2), np.cross(q1, q2))
            if abs(inter_img[2]) < 1e-6:
                continue
            ix, iy = inter_img[0] / inter_img[2], inter_img[1] / inter_img[2]
            if -img_w <= ix <= img_w * 2 and -img_h <= iy <= img_h * 2:
                init_img_pts.append([float(ix), float(iy)])
                init_rink_pts.append([float(rx), float(ry)])

    if len(init_img_pts) < 4:
        return None

    img_arr = np.array(init_img_pts, dtype=np.float64)
    rink_arr = np.array(init_rink_pts, dtype=np.float64)

    method = 0 if len(init_img_pts) == 4 else cv2.USAC_MAGSAC
    H_r2i, mask = cv2.findHomography(rink_arr, img_arr, method=method, ransacReprojThreshold=25.0)
    if H_r2i is None:
        return None
    if mask is not None and int(mask.sum()) >= 4:
        inl = mask.ravel().astype(bool)
        H_ref, _ = cv2.findHomography(rink_arr[inl], img_arr[inl], method=0)
        if H_ref is not None:
            H_r2i = H_ref
    H_r2i = H_r2i / H_r2i[2, 2]

    # Jointly refine H_r2i on ALL clicked points + ALL drawn line endpoints via Levenberg-Marquardt!
    if valid_lines or len(points) > 4:
        pts_img = np.array([[p[0], p[1]] for p in points], dtype=np.float64) if points else np.empty((0, 2))
        pts_rink = np.array([[p[2], p[3]] for p in points], dtype=np.float64) if points else np.empty((0, 2))

        # Normalize line residuals into approximate pixel scale using local image scale (~25 px/m)
        px_per_m = max(12.0, img_w / 60.0)

        def residuals(h_vec: np.ndarray) -> np.ndarray:
            H = np.array(
                [[h_vec[0], h_vec[1], h_vec[2]], [h_vec[3], h_vec[4], h_vec[5]], [h_vec[6], h_vec[7], 1.0]],
                dtype=np.float64,
            )
            res_parts = []
            if len(pts_rink) > 0:
                hom = np.hstack([pts_rink, np.ones((len(pts_rink), 1))]) @ H.T
                z = np.where(np.abs(hom[:, 2:3]) < 1e-7, 1e-7, hom[:, 2:3])
                pred = hom[:, :2] / z
                res_parts.append((pred - pts_img).ravel())

            if valid_lines:
                try:
                    H_inv = np.linalg.inv(H)
                except np.linalg.LinAlgError:
                    res_parts.append(np.full(len(valid_lines) * 2, 500.0))
                else:
                    l_res = []
                    for ln in valid_lines:
                        a, b, c = IIHF_LINE_EQUATIONS[ln.line_id]
                        for ex, ey in ((ln.img_x1, ln.img_y1), (ln.img_x2, ln.img_y2)):
                            v = H_inv @ np.array([ex, ey, 1.0])
                            z = v[2] if abs(v[2]) > 1e-7 else 1e-7
                            rx, ry = v[0] / z, v[1] / z
                            # Signed perpendicular distance to the official rink line (scaled to px)
                            l_res.append((a * rx + b * ry + c) * px_per_m)
                    res_parts.append(np.array(l_res, dtype=np.float64))

            return np.concatenate(res_parts)

        h0 = H_r2i.ravel()[:8]
        sol = least_squares(residuals, h0, method="lm", max_nfev=200)
        H_opt = np.array(
            [[sol.x[0], sol.x[1], sol.x[2]], [sol.x[3], sol.x[4], sol.x[5]], [sol.x[6], sol.x[7], 1.0]],
            dtype=np.float64,
        )
        if np.all(np.isfinite(H_opt)):
            H_r2i = H_opt

    try:
        H_i2r = np.linalg.inv(H_r2i)
        H_i2r = H_i2r / H_i2r[2, 2]
        H_r2i = H_r2i / H_r2i[2, 2]
    except np.linalg.LinAlgError:
        return None

    # Compute per-point reprojection errors in image pixels
    per_point_errs: list[float] = []
    if points:
        pr = np.array([[p[2], p[3]] for p in points], dtype=np.float64)
        pi = np.array([[p[0], p[1]] for p in points], dtype=np.float64)
        hom = np.hstack([pr, np.ones((len(pr), 1))]) @ H_r2i.T
        pred = hom[:, :2] / hom[:, 2:3]
        per_point_errs = [round(float(e), 1) for e in np.linalg.norm(pred - pi, axis=1)]

    med_err = round(float(np.median(per_point_errs)), 1) if per_point_errs else 0.0
    return H_i2r, H_r2i, med_err, per_point_errs


def _extract_so3_step_from_inter_H(
    M_t: np.ndarray,
    focal_px: float,
    img_w: int,
    img_h: int,
    static_px_thresh: float = 0.55,
) -> tuple[np.ndarray, float, bool]:
    """Decompose a frame-to-frame image homography M_{t->t+1} into pure 3D rotation dR in SO(3) + zoom ratio.

    Includes a static-camera deadzone: if median image motion across the frame is < static_px_thresh,
    returns (I, 1.0, True) so stationary cameras (like wide/birds-eye cams) have ZERO random-walk drift!
    """
    # Check median displacement across a 3x3 grid inside the lower/middle 70% of the frame (the ice!)
    xs = [img_w * 0.2, img_w * 0.5, img_w * 0.8]
    ys = [img_h * 0.3, img_h * 0.55, img_h * 0.8]
    grid = np.array([[x, y, 1.0] for x in xs for y in ys], dtype=np.float64)
    moved = grid @ M_t.T
    moved_xy = moved[:, :2] / np.where(np.abs(moved[:, 2:3]) < 1e-9, 1e-9, moved[:, 2:3])
    shifts = np.linalg.norm(moved_xy - grid[:, :2], axis=1)
    med_shift = float(np.median(shifts))

    # Estimate zoom ratio from centered homography: M_c = diag(f1,f1,1) @ dR @ diag(1/f0,1/f0,1)
    cx, cy = img_w * 0.5, img_h * 0.5
    T_to_c = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_from_c = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    M_c = T_to_c @ M_t @ T_from_c
    if abs(M_c[2, 2]) > 1e-9:
        M_c = M_c / M_c[2, 2]

    # Top-left 2x2 determinant gives approximate area zoom factor s^2
    det2 = float(M_c[0, 0] * M_c[1, 1] - M_c[0, 1] * M_c[1, 0])
    zoom_ratio = math.sqrt(max(0.85, min(1.18, det2))) if det2 > 0 else 1.0

    # Static camera deadzone: eliminate random-walk drift completely when camera isn't moving!
    if med_shift < static_px_thresh and abs(zoom_ratio - 1.0) < 0.0025:
        return np.eye(3, dtype=np.float64), 1.0, True

    f0 = max(300.0, focal_px)
    f1 = max(300.0, f0 * zoom_ratio)
    K0_inv = np.array([[1.0 / f0, 0.0, -cx / f0], [0.0, 1.0 / f0, -cy / f0], [0.0, 0.0, 1.0]], dtype=np.float64)
    K1_inv = np.array([[1.0 / f1, 0.0, -cx / f1], [0.0, 1.0 / f1, -cy / f1], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Kabsch 3D unit-ray alignment (NEVER multiplies noisy M[2,0] by f!):
    # Back-project a 5x5 grid of image points p_i and M_t(p_i) to 3D unit camera rays u_i, v_i,
    # then solve exact optimal 3D rotation dR in SO(3) minimizing sum ||dR u_i - v_i||^2!
    gxs = np.linspace(img_w * 0.15, img_w * 0.85, 5)
    gys = np.linspace(img_h * 0.20, img_h * 0.85, 5)
    pts0 = np.array([[x, y, 1.0] for x in gxs for y in gys], dtype=np.float64)
    pts1_h = pts0 @ M_t.T
    pts1 = pts1_h / np.where(np.abs(pts1_h[:, 2:3]) < 1e-9, 1e-9, pts1_h[:, 2:3])

    u = (K0_inv @ pts0.T).T
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = (K1_inv @ pts1.T).T
    v /= np.linalg.norm(v, axis=1, keepdims=True)

    H_cov = v.T @ u
    U, _, Vt = np.linalg.svd(H_cov)
    dR = U @ Vt
    if np.linalg.det(dR) < 0:
        U[:, -1] *= -1.0
        dR = U @ Vt

    # Sanity-clamp absurd single-frame rotation (> 12 deg/frame)
    trace_val = max(-1.0, min(1.0, (float(np.trace(dR)) - 1.0) * 0.5))
    angle = math.acos(trace_val)
    if angle > math.radians(12.0):
        return np.eye(3, dtype=np.float64), 1.0, True

    # Clamp single-frame zoom change to realistic broadcast zoom speed (<= 2.5%/frame)
    zoom_ratio = max(0.975, min(1.025, zoom_ratio))
    return dR, zoom_ratio, False


def _rotation_to_homography(
    camera_pos: np.ndarray,
    R: np.ndarray,
    focal_px: float,
    img_w: int,
    img_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact planar z=0 homographies (H_r2i, H_i2r) from 3D tripod pos, rotation R, and focal length."""
    cx, cy = img_w * 0.5, img_h * 0.5
    K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    t = -R @ camera_pos
    H_r2i = K @ np.column_stack([R[:, 0], R[:, 1], t])
    H_r2i = H_r2i / (H_r2i[2, 2] if abs(H_r2i[2, 2]) > 1e-12 else 1.0)
    H_i2r = np.linalg.inv(H_r2i)
    H_i2r = H_i2r / (H_i2r[2, 2] if abs(H_i2r[2, 2]) > 1e-12 else 1.0)
    return H_r2i, H_i2r


def solve_shot_ptz_trajectory(
    shot_start: int,
    shot_end: int,
    anchor_frames: list[int],
    anchor_H_r2i: list[np.ndarray],
    inter_M: dict[int, np.ndarray],
    img_w: int,
    img_h: int,
    fps: float,
    spec: RinkSpec = IIHF_RINK,
    known_tripod_pos: tuple[float, float, float] | None = None,
    max_tripod_err_px: float | None = None,
    anchor_weights: list[float] | None = None,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], TripodCameraModel] | None:
    """Solve a physically exact 3D fixed-tripod camera trajectory (pan, tilt, roll, zoom) across a shot!

    1. Uses known_tripod_pos (e.g. from Arena Profile, instant <0.3s) OR jointly fits ONE shared 3D
       tripod position C = (X_c, Y_c, Z_c) across all anchors in the shot.
    2. Converts inter-frame static-ad motion M_{t->t+1} into pure SO(3) 3D rotation steps dR_t + zoom
       (with a static-camera deadzone => 0.00 px drift on stationary cameras!).
    3. Between consecutive anchors [a, b], integrates dR_t forward and smoothly distributes the small
       endpoint rotation error via Rodrigues axis-angle SLERP (and linear log-focal interpolation).
    4. Returns exact (H_i2r, H_r2i) for every frame in [shot_start .. shot_end].
    """
    if not anchor_frames:
        return None

    sub_poses: list[PTZPose] = []
    if known_tripod_pos is not None:
        tripod = TripodCameraModel(position_m=known_tripod_pos, img_w=img_w, img_h=img_h)
    else:
        # Subsample up to 24 evenly spaced anchors for fast 3D tripod estimation if shot has many anchors
        if len(anchor_frames) > 24:
            pick = np.linspace(0, len(anchor_frames) - 1, 24, dtype=int)
            sub_H = [anchor_H_r2i[i] for i in pick]
        else:
            sub_H = anchor_H_r2i
        try:
            tripod, sub_poses, _ = estimate_3d_tripod_from_homographies(sub_H, img_w, img_h, spec=spec)
        except Exception:
            return None

    C = np.array(tripod.position_m, dtype=np.float64)

    # Recover exact (R_k, f_k) on the shared tripod C for every selected anchor
    anchor_R: dict[int, np.ndarray] = {}
    anchor_f: dict[int, float] = {}
    if known_tripod_pos is None and len(anchor_frames) <= 24 and len(sub_poses) == len(anchor_frames):
        for f_idx, pose in zip(anchor_frames, sub_poses):
            anchor_R[f_idx] = _rotation_from_pan_tilt_roll(pose.pan_rad, pose.tilt_rad, pose.roll_rad)
            anchor_f[f_idx] = pose.focal_px
    else:
        # Scale anchor budget with shot length (~1 anchor per 0.75s, up to 360) so long
        # full-period shots keep dense anchors instead of drifting across 12s+ gaps!
        shot_len = max(1, shot_end - shot_start + 1)
        n_buckets = max(24, min(360, int(round(shot_len / max(fps * 0.75, 10.0)))))
        n_anc = len(anchor_frames)
        if n_anc <= n_buckets + 4:
            selected_idxs = list(range(n_anc))
        else:
            weights = anchor_weights if (anchor_weights and len(anchor_weights) == n_anc) else [1.0] * n_anc
            chosen: set[int] = {0, n_anc - 1}
            # Preserve edges of any large temporal gap (> ~0.6s)
            gap_thresh = max(12, int(round(fps * 0.6)))
            for i in range(n_anc - 1):
                if anchor_frames[i + 1] - anchor_frames[i] >= gap_thresh:
                    chosen.add(i)
                    chosen.add(i + 1)
            # Pick highest-weight anchor in each evenly spaced bucket
            buckets = np.array_split(np.arange(n_anc), n_buckets)
            for b in buckets:
                if len(b) > 0:
                    best_i = int(max(b, key=lambda idx: weights[int(idx)]))
                    chosen.add(best_i)
            selected_idxs = sorted(chosen)

        fitted: list[tuple[int, PTZPose, float]] = []
        last_ptz: tuple[float, float, float, float] | None = None
        for idx in selected_idxs:
            f_idx = anchor_frames[idx]
            fit = fit_ptz_to_homography_with_err(
                tripod, anchor_H_r2i[idx], spec=spec, init_ptz=last_ptz
            )
            if fit is not None:
                fitted.append((f_idx, fit[0], fit[1]))
                last_ptz = (fit[0].pan_rad, fit[0].tilt_rad, fit[0].roll_rad, fit[0].focal_px)

        if not fitted:
            return None

        # Reject physically impossible skewed/collinear 8-DOF matches (when cleaner anchors exist!)
        # Uses an adaptive gate (2.2x shot median, floor 8px) to strip out breathing/zoom-spike frames!
        if max_tripod_err_px is not None:
            errs_only = [item[2] for item in fitted]
            med_terr = float(np.median(errs_only))
            eff_max = min(max_tripod_err_px, max(8.5, med_terr * 2.2))
            clean = [item for item in fitted if item[2] <= eff_max]
            if len(clean) >= 2:
                fitted = clean
            else:
                clean_loose = [item for item in fitted if item[2] <= max_tripod_err_px]
                if len(clean_loose) >= 2:
                    fitted = clean_loose
                elif clean_loose:
                    fitted = sorted(fitted, key=lambda item: item[2])[: max(1, min(3, len(fitted)))]

        # Suppress single-anchor focal-length glitches (>8% sudden jump up & back down in <1s)
        if len(fitted) >= 5:
            f_vals = np.array([item[1].focal_px for item in fitted], dtype=np.float64)
            f_med = np.array(
                [float(np.median(f_vals[max(0, i - 2) : min(len(f_vals), i + 3)])) for i in range(len(f_vals))],
                dtype=np.float64,
            )
            cleaned_f: list[tuple[int, PTZPose, float]] = []
            for i, (f_idx, pose, terr) in enumerate(fitted):
                rel_dev = abs(pose.focal_px - f_med[i]) / max(f_med[i], 1.0)
                if rel_dev > 0.08 and terr > 4.0:
                    # Drop focal-breathing outlier (optical flow + SLERP bridges smoothly!)
                    continue
                cleaned_f.append((f_idx, pose, terr))
            if len(cleaned_f) >= 2:
                fitted = cleaned_f

        for f_idx, pose, _ in fitted:
            anchor_R[f_idx] = _rotation_from_pan_tilt_roll(pose.pan_rad, pose.tilt_rad, pose.roll_rad)
            anchor_f[f_idx] = pose.focal_px

    sorted_anc = sorted(anchor_R.keys())
    if not sorted_anc:
        return None

    frame_R: dict[int, np.ndarray] = {}
    frame_f: dict[int, float] = {}

    # 1. Propagate BACKWARD before the first anchor using pure SO(3) steps
    first_a = sorted_anc[0]
    frame_R[first_a] = anchor_R[first_a]
    frame_f[first_a] = anchor_f[first_a]
    cur_R = anchor_R[first_a]
    cur_f = anchor_f[first_a]
    for f in range(first_a - 1, shot_start - 1, -1):
        M = inter_M.get(f)
        if M is None:
            break
        dR, zr, _ = _extract_so3_step_from_inter_H(M, cur_f, img_w, img_h)
        cur_R = dR.T @ cur_R
        cur_f = max(img_w * 0.32, min(img_w * 4.5, cur_f / zr))
        frame_R[f] = cur_R
        frame_f[f] = cur_f

    # 2. Between each consecutive pair of anchors [a, b]: integrate SO(3) + SLERP-distribute residual!
    for k in range(len(sorted_anc) - 1):
        fa, fb = sorted_anc[k], sorted_anc[k + 1]
        Ra, Rb = anchor_R[fa], anchor_R[fb]
        fa_f, fb_f = anchor_f[fa], anchor_f[fb]

        # Integrate forward from fa to fb
        pred_R: dict[int, np.ndarray] = {fa: Ra}
        pred_logf: dict[int, float] = {fa: math.log(fa_f)}
        cur_R = Ra
        cur_f = fa_f
        for f in range(fa + 1, fb + 1):
            M = inter_M.get(f - 1)
            if M is not None:
                dR, zr, _ = _extract_so3_step_from_inter_H(M, cur_f, img_w, img_h)
                cur_R = dR @ cur_R
                cur_f = max(img_w * 0.32, min(img_w * 4.5, cur_f * zr))
            pred_R[f] = cur_R
            pred_logf[f] = math.log(cur_f)

        # Residual rotation at fb: R_err @ pred_R[fb] = Rb => R_err = Rb @ pred_R[fb].T
        R_err = Rb @ pred_R[fb].T
        rvec_err, _ = cv2.Rodrigues(R_err)
        rvec_err = rvec_err.ravel()
        logf_err = math.log(fb_f) - pred_logf[fb]

        span = max(1, fb - fa)
        for f in range(fa, fb + 1):
            alpha = (f - fa) / span
            R_corr, _ = cv2.Rodrigues(rvec_err * alpha)
            frame_R[f] = R_corr @ pred_R[f]
            frame_f[f] = math.exp(pred_logf[f] + logf_err * alpha)

    # 3. Propagate FORWARD after the last anchor using pure SO(3) steps
    last_a = sorted_anc[-1]
    frame_R[last_a] = anchor_R[last_a]
    frame_f[last_a] = anchor_f[last_a]
    cur_R = anchor_R[last_a]
    cur_f = anchor_f[last_a]
    for f in range(last_a + 1, shot_end + 1):
        M = inter_M.get(f - 1)
        if M is None:
            break
        dR, zr, _ = _extract_so3_step_from_inter_H(M, cur_f, img_w, img_h)
        cur_R = dR @ cur_R
        cur_f = max(img_w * 0.32, min(img_w * 4.5, cur_f * zr))
        frame_R[f] = cur_R
        frame_f[f] = cur_f

    # 4. Reconstruct exact homographies from the smooth 3D PTZ trajectory
    out_H: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for f in sorted(frame_R.keys()):
        try:
            H_r2i, H_i2r = _rotation_to_homography(C, frame_R[f], frame_f[f], img_w, img_h)
            out_H[f] = (H_i2r, H_r2i)
        except np.linalg.LinAlgError:
            continue

    return out_H, tripod


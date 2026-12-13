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
    # Initial guess: typical hockey arena main broadcast booth (center ice, 14m behind near boards, 11m high)
    x0 = [spec.length_m * 0.5, spec.width_m + 14.0, 11.0]
    lb = [5.0, spec.width_m + 2.0, 3.5]
    ub = [spec.length_m - 5.0, spec.width_m + 55.0, 35.0]

    for r_pts, _ in view_corrs:
        # Point camera initially toward mean visible rink point
        mean_r = r_pts.mean(axis=0)
        dx = mean_r[0] - x0[0]
        dy = x0[1] - mean_r[1]
        pan0 = math.atan2(dx, max(1.0, dy))
        tilt0 = math.atan2(x0[2], math.hypot(dx, dy))
        x0.extend([pan0, tilt0, 0.0, img_w * 1.05])
        lb.extend([-1.35, 0.05, -0.22, img_w * 0.32])
        ub.extend([1.35, 1.30, 0.22, img_w * 4.5])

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


def fit_ptz_to_homography(
    tripod: TripodCameraModel,
    H_r2i_init: np.ndarray,
    spec: RinkSpec = IIHF_RINK,
) -> PTZPose | None:
    """Project any noisy 8-DOF homography onto the exact 4-DOF PTZ manifold of a known 3D tripod!

    Eliminates impossible skew/stretch while preserving exact camera pan/tilt/zoom.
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
    mean_r = r_pts.mean(axis=0)
    dx = mean_r[0] - C[0]
    dy = C[1] - mean_r[1]
    x0 = np.array([math.atan2(dx, max(1.0, dy)), math.atan2(C[2], math.hypot(dx, dy)), 0.0, tripod.img_w * 1.05])
    lb = np.array([-1.35, 0.05, -0.22, tripod.img_w * 0.32])
    ub = np.array([1.35, 1.30, 0.22, tripod.img_w * 4.5])

    def res(p):
        H = homography_from_ptz(C, p[0], p[1], p[2], p[3], tripod.img_w, tripod.img_h)
        h = np.hstack([r_pts, np.ones((len(r_pts), 1))]) @ H.T
        z = np.where(np.abs(h[:, 2:3]) < 1e-6, 1e-6, h[:, 2:3])
        return ((h[:, :2] / z) - img_pts).ravel()

    sol = least_squares(res, x0, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=4.0, max_nfev=120)
    pan, tilt, roll, f_px = sol.x
    H_r2i = homography_from_ptz(C, pan, tilt, roll, f_px, tripod.img_w, tripod.img_h)
    H_i2r = np.linalg.inv(H_r2i)
    H_i2r = H_i2r / H_i2r[2, 2]
    return PTZPose(float(pan), float(tilt), float(roll), float(f_px), H_r2i, H_i2r)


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

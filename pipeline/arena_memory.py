"""Arena Visual Memory: RootSIFT static-ad/board localization for zero-drift, full-game calibration.

Core insight:
A hockey arena's main broadcast camera sits on the same fixed tripod for the entire 60-minute game
(and the entire season). Every static ad, board logo, glass stanchion, and ice graphic creates
hundreds of repeatable local texture features that NEVER suffer from overhead line glare.

By storing 1–5 calibrated reference views (e.g. Left Zone, Center Ice, Right Zone) in an Arena Profile
(`data/arenas/<arena_id>/arena.pkl`), ANY frame of ANY period of ANY game in that arena can localize
directly against the Arena Visual Memory via player-masked RootSIFT + USAC_MAGSAC:
  - Works across unlimited whistle stops, replays, and behind-the-net cuts
  - Zero cumulative drift from minute 00:00 to minute 60:00
  - Automatically rejects non-main-cam shots (behind-net, close-ups, graphics match ~0 inliers)
  - Requires calibrating an arena ONCE (2–3 frames) for an entire season of home games!
"""

from __future__ import annotations

import json
import math
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pipeline.homography import (
    FrameHomography,
    check_homography_geometry,
    project_points,
)
from pipeline.rink_template import IIHF_RINK, RinkSpec

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARENAS_DIR = PROJECT_ROOT / "data" / "arenas"
ARENAS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class ArenaReferenceView:
    view_id: str
    source_clip: str
    frame_idx: int
    img_w: int
    img_h: int
    scale: float
    H_img_to_rink: np.ndarray  # full-res image px -> rink meters
    kp_xy_full: np.ndarray  # (N, 2) full-res pixel coords
    kp_rink_xy: np.ndarray  # (N, 2) exact rink meters for each static SIFT feature
    descriptors: np.ndarray  # (N, 128) float32 RootSIFT descriptors


def _build_static_mask(
    sw: int,
    sh: int,
    scale: float,
    player_boxes: list[list[float]] | None = None,
) -> np.ndarray:
    """Mask out TV scorebug/logo corners and moving player/goalie/referee bounding boxes."""
    mask = np.full((sh, sw), 255, dtype=np.uint8)
    # Exclude common TV HUD corners
    mask[: int(sh * 0.14), : int(sw * 0.28)] = 0
    mask[: int(sh * 0.16), int(sw * 0.82) :] = 0
    mask[int(sh * 0.84) :, : int(sw * 0.42)] = 0
    if player_boxes:
        pad = int(round(24 * scale))
        for x1, y1, x2, y2 in player_boxes:
            mx1 = max(0, int(x1 * scale) - pad)
            my1 = max(0, int(y1 * scale) - pad)
            mx2 = min(sw, int(x2 * scale) + pad)
            my2 = min(sh, int(y2 * scale) + pad)
            mask[my1:my2, mx1:mx2] = 0
    return mask


def _extract_rootsift(
    frame_bgr: np.ndarray,
    player_boxes: list[list[float]] | None = None,
    target_width: int = 960,
    max_features: int = 1200,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract player-masked RootSIFT keypoints (in full-res px) and L1-normalized sqrt descriptors."""
    img_h, img_w = frame_bgr.shape[:2]
    scale = min(1.0, target_width / max(img_w, 1))
    sw, sh = int(round(img_w * scale)), int(round(img_h * scale))
    gray = cv2.cvtColor(cv2.resize(frame_bgr, (sw, sh)), cv2.COLOR_BGR2GRAY)
    mask = _build_static_mask(sw, sh, scale, player_boxes)

    sift = cv2.SIFT_create(nfeatures=max_features, contrastThreshold=0.025, edgeThreshold=12)
    kps, desc = sift.detectAndCompute(gray, mask)
    if not kps or desc is None or len(kps) == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 128), dtype=np.float32), scale

    # RootSIFT normalization (dramatically boosts matching precision under arena lighting/glare)
    desc = desc.astype(np.float32)
    desc /= desc.sum(axis=1, keepdims=True) + 1e-7
    desc = np.sqrt(desc)

    xy_full = np.array([[kp.pt[0] / scale, kp.pt[1] / scale] for kp in kps], dtype=np.float64)
    return xy_full, desc, scale


def create_reference_view(
    frame_bgr: np.ndarray,
    H_img_to_rink: np.ndarray,
    *,
    source_clip: str,
    frame_idx: int,
    player_boxes: list[list[float]] | None = None,
    view_id: str | None = None,
) -> ArenaReferenceView:
    """Build a reusable RootSIFT reference view from a calibrated broadcast frame."""
    img_h, img_w = frame_bgr.shape[:2]
    xy_full, desc, scale = _extract_rootsift(frame_bgr, player_boxes=player_boxes, max_features=1600)
    rink_xy = project_points(H_img_to_rink, xy_full) if len(xy_full) > 0 else np.empty((0, 2), dtype=np.float64)

    # Keep features with finite projections (note: boards/stands project slightly outside [0,60]x[0,30]
    # and STILL obey the exact zero-parallax fixed-tripod homography! So keep generous bounds.)
    if len(xy_full) > 0:
        finite = np.all(np.isfinite(rink_xy), axis=1) & (np.abs(rink_xy[:, 0]) < 150) & (np.abs(rink_xy[:, 1]) < 150)
        xy_full = xy_full[finite]
        rink_xy = rink_xy[finite]
        desc = desc[finite]

    vid = view_id or f"{source_clip}_f{frame_idx}"
    return ArenaReferenceView(
        view_id=vid,
        source_clip=source_clip,
        frame_idx=frame_idx,
        img_w=img_w,
        img_h=img_h,
        scale=scale,
        H_img_to_rink=H_img_to_rink.copy(),
        kp_xy_full=xy_full,
        kp_rink_xy=rink_xy,
        descriptors=desc,
    )


def safe_arena_id(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip().lower()).strip("_")
    return slug or "arena"


def load_arena_tripod(
    arena_id: str, arenas_dir: Path = ARENAS_DIR
) -> tuple[float, float, float] | None:
    """Return the solved 3D camera booth tripod position (x_m, y_m, z_m) from meta.json if present."""
    meta_path = arenas_dir / safe_arena_id(arena_id) / "meta.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        t = meta.get("tripod_3d")
        if t and all(k in t for k in ("x_m", "y_m", "z_m")):
            return (float(t["x_m"]), float(t["y_m"]), float(t["z_m"]))
    except Exception:
        return None
    return None


def list_arenas(arenas_dir: Path = ARENAS_DIR) -> list[dict[str, Any]]:
    arenas_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for d in sorted(arenas_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        meta_file = d / "meta.json"
        if d.is_dir() and meta_file.exists():
            try:
                out.append(json.loads(meta_file.read_text(encoding="utf-8")))
            except Exception:
                continue
    return out


def load_arena_views(arena_id: str, arenas_dir: Path = ARENAS_DIR) -> list[ArenaReferenceView]:
    pkl_path = arenas_dir / safe_arena_id(arena_id) / "views.pkl"
    if not pkl_path.exists():
        return []
    with pkl_path.open("rb") as fp:
        return pickle.load(fp)


def save_arena_views(
    arena_id: str,
    display_name: str,
    views: list[ArenaReferenceView],
    arenas_dir: Path = ARENAS_DIR,
) -> dict[str, Any]:
    from pipeline.ptz_camera import estimate_3d_tripod_from_homographies

    aid = safe_arena_id(arena_id)
    d = arenas_dir / aid
    d.mkdir(parents=True, exist_ok=True)
    with (d / "views.pkl").open("wb") as fp:
        pickle.dump(views, fp, protocol=pickle.HIGHEST_PROTOCOL)

    tripod_info = None
    if views:
        try:
            Hs_r2i = [np.linalg.inv(v.H_img_to_rink) for v in views]
            model, _, ptz_err = estimate_3d_tripod_from_homographies(
                Hs_r2i, views[0].img_w, views[0].img_h
            )
            tripod_info = {
                "x_m": model.position_m[0],
                "y_m": model.position_m[1],
                "z_m": model.position_m[2],
                "ptz_err_px": ptz_err,
            }
        except Exception:
            tripod_info = None

    meta = {
        "arena_id": aid,
        "name": display_name.strip() or aid,
        "view_count": len(views),
        "tripod_3d": tripod_info,
        "views": [
            {
                "view_id": v.view_id,
                "source_clip": v.source_clip,
                "frame_idx": v.frame_idx,
                "features": int(len(v.kp_xy_full)),
            }
            for v in views
        ],
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def localize_frame_against_arena(
    frame_idx: int,
    frame_bgr: np.ndarray,
    views: list[ArenaReferenceView],
    player_boxes: list[list[float]] | None = None,
    min_inliers: int = 24,
    ratio_thresh: float = 0.76,
    reproj_thresh_px_1080: float = 8.0,
    spec: RinkSpec = IIHF_RINK,
) -> FrameHomography:
    """Match a single broadcast frame against saved Arena Visual Memory views via RootSIFT + MAGSAC.

    Because fixed-tripod cameras induce a depth-independent 3x3 homography across ALL static arena
    surfaces (ice ads, board ads, glass, rafters), matching frame_t -> ref_view gives H_ref_to_frame,
    and composing with H_ref_to_rink yields exact, zero-drift rink calibration H_frame_to_rink!
    """
    img_h, img_w = frame_bgr.shape[:2]
    if not views:
        return FrameHomography(frame_idx, False, -1, None, None, 999.0, 0, 0)

    q_xy, q_desc, _ = _extract_rootsift(frame_bgr, player_boxes=player_boxes, max_features=1200)
    if len(q_desc) < min_inliers:
        return FrameHomography(frame_idx, False, -1, None, None, 999.0, len(q_desc), 0)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    reproj_thresh = reproj_thresh_px_1080 * max(img_w / 1920.0, 0.5)

    def _has_2d_spread(pts_px: np.ndarray) -> bool:
        if len(pts_px) < 4:
            return False
        span_x = float(pts_px[:, 0].max() - pts_px[:, 0].min()) / max(img_w, 1)
        span_y = float(pts_px[:, 1].max() - pts_px[:, 1].min()) / max(img_h, 1)
        if span_x < 0.16 or span_y < 0.08:
            return False
        q_norm = np.column_stack([pts_px[:, 0] / max(img_w, 1), pts_px[:, 1] / max(img_h, 1)])
        q_centered = q_norm - q_norm.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(q_centered, compute_uv=False)
        minor_std = float(sv[1]) / math.sqrt(len(pts_px)) if len(sv) >= 2 else 0.0
        return minor_std >= 0.020

    best_fh: FrameHomography | None = None
    best_score = -1.0
    pooled_q: list[np.ndarray] = []
    pooled_r: list[np.ndarray] = []
    total_good_kps = 0
    per_view_min = max(14, min_inliers - 8)

    for view in views:
        if len(view.descriptors) < per_view_min:
            continue
        knn = bf.knnMatch(q_desc, view.descriptors, k=2)
        good_q = []
        good_r = []
        good_rk = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < ratio_thresh * n.distance:
                good_q.append(q_xy[m.queryIdx])
                good_r.append(view.kp_xy_full[m.trainIdx])
                good_rk.append(view.kp_rink_xy[m.trainIdx])

        if len(good_q) < per_view_min:
            continue

        pts_q = np.array(good_q, dtype=np.float64)
        pts_r = np.array(good_r, dtype=np.float64)
        pts_rk = np.array(good_rk, dtype=np.float64)

        # Solve fixed-tripod image-to-image homography: ref_view px -> query frame px
        H_ref2q, mask = cv2.findHomography(
            pts_r, pts_q, method=cv2.USAC_MAGSAC, ransacReprojThreshold=reproj_thresh, maxIters=2500
        )
        if H_ref2q is None or mask is None:
            continue

        inl = mask.ravel().astype(bool)
        n_inl = int(inl.sum())
        if n_inl < per_view_min:
            continue

        # Collect per-view geometric inliers for multi-view pooling (cap to 75 per view so redundant
        # views on one side of the rink don't drown out a single view covering the other side!)
        q_inl_v = pts_q[inl]
        rk_inl_v = pts_rk[inl]
        if len(q_inl_v) > 75:
            pick = np.linspace(0, len(q_inl_v) - 1, 75, dtype=int)
            q_inl_v = q_inl_v[pick]
            rk_inl_v = rk_inl_v[pick]
        pooled_q.append(q_inl_v)
        pooled_r.append(rk_inl_v)
        total_good_kps += len(good_q)

        if n_inl < min_inliers:
            continue

        # Reject degenerate 1D collinear board-ad strips (which fit ads to ~1px while twisting the ice plane!)
        if not _has_2d_spread(pts_q[inl]):
            continue

        # Refine least-squares on inliers for sub-pixel accuracy
        H_ref2q_ref, _ = cv2.findHomography(pts_r[inl], pts_q[inl], method=0)
        if H_ref2q_ref is not None:
            H_ref2q = H_ref2q_ref

        proj_q = project_points(H_ref2q, pts_r[inl])
        med_err = float(np.median(np.linalg.norm(proj_q - pts_q[inl], axis=1)))
        if med_err > reproj_thresh * 1.1:
            continue

        # Compose: query_img -> ref_img -> rink_m
        try:
            H_q2ref = np.linalg.inv(H_ref2q)
            H_q2rink = view.H_img_to_rink @ H_q2ref
            H_q2rink = H_q2rink / H_q2rink[2, 2]
            H_rink2q = np.linalg.inv(H_q2rink)
            H_rink2q = H_rink2q / H_rink2q[2, 2]
        except np.linalg.LinAlgError:
            continue

        if not check_homography_geometry(H_q2rink, img_w, img_h, spec):
            continue

        score = float(n_inl) / (1.0 + med_err)
        if score > best_score:
            best_score = score
            best_fh = FrameHomography(
                frame_idx=frame_idx,
                valid=True,
                segment_id=-1,
                H_img_to_rink=H_q2rink,
                H_rink_to_img=H_rink2q,
                reproj_err_px=med_err,
                num_keypoints=len(good_q),
                num_inliers=n_inl,
                interpolated=False,
                raw_keypoints=None,
            )

    # Multi-view pooled solve: when >= 2 arena views overlap this frame (e.g. Center Ice + Right Zone),
    # solve ONE joint homography across all pooled static-arena matches so we INTERPOLATE across the
    # full width of the frame instead of extrapolating blind from a single side!
    if len(pooled_q) >= 2:
        all_q = np.vstack(pooled_q)
        all_r = np.vstack(pooled_r)
        H_rk2q, p_mask = cv2.findHomography(
            all_r, all_q, method=cv2.USAC_MAGSAC, ransacReprojThreshold=reproj_thresh, maxIters=3000
        )
        if H_rk2q is not None and p_mask is not None:
            p_inl = p_mask.ravel().astype(bool)
            n_pinl = int(p_inl.sum())
            if n_pinl >= min_inliers and _has_2d_spread(all_q[p_inl]):
                H_rk2q_ref, _ = cv2.findHomography(all_r[p_inl], all_q[p_inl], method=0)
                if H_rk2q_ref is not None:
                    H_rk2q = H_rk2q_ref
                proj_p = project_points(H_rk2q, all_r[p_inl])
                p_err = float(np.median(np.linalg.norm(proj_p - all_q[p_inl], axis=1)))
                if p_err <= reproj_thresh * 1.1:
                    try:
                        H_q2rk = np.linalg.inv(H_rk2q)
                        H_q2rk = H_q2rk / H_q2rk[2, 2]
                        H_rk2q = H_rk2q / H_rk2q[2, 2]
                    except np.linalg.LinAlgError:
                        H_q2rk = None
                    if H_q2rk is not None and check_homography_geometry(H_q2rk, img_w, img_h, spec):
                        # Prefer pooled solution whenever it widens coverage or matches/beats best single view
                        single_inl = best_fh.num_inliers if best_fh is not None else 0
                        if best_fh is None or n_pinl >= int(single_inl * 0.85):
                            return FrameHomography(
                                frame_idx=frame_idx,
                                valid=True,
                                segment_id=-1,
                                H_img_to_rink=H_q2rk,
                                H_rink_to_img=H_rk2q,
                                reproj_err_px=p_err,
                                num_keypoints=total_good_kps,
                                num_inliers=n_pinl,
                                interpolated=False,
                                raw_keypoints=None,
                            )

    if best_fh is not None:
        return best_fh
    return FrameHomography(frame_idx, False, -1, None, None, 999.0, 0, 0)


def localize_video_against_arena(
    video_path: Path,
    views: list[ArenaReferenceView],
    player_boxes_by_frame: dict[int, list[list[float]]],
    total_frames: int,
    stride: int = 6,
    spec: RinkSpec = IIHF_RINK,
) -> list[FrameHomography]:
    """Localize every `stride`-th frame of a video against an Arena Profile (thread-pooled RootSIFT).

    Intermediate frames between stride anchors are then filled with sub-pixel precision by our
    static-ad optical-flow camera stabilizer (eliminating drift across 60-minute games!).
    """
    from concurrent.futures import ThreadPoolExecutor

    out = [
        FrameHomography(f, False, -1, None, None, 999.0, 0, 0) for f in range(total_frames)
    ]
    if not views:
        return out

    def _run_chunk(batch: list[tuple[int, np.ndarray]]) -> list[FrameHomography]:
        return [
            localize_frame_against_arena(
                fi,
                fr,
                views,
                player_boxes=player_boxes_by_frame.get(fi),
                spec=spec,
            )
            for fi, fr in batch
        ]

    cap = cv2.VideoCapture(str(video_path))
    f_idx = 0
    chunk: list[tuple[int, np.ndarray]] = []
    BATCH_FRAMES = 24
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = []
        while f_idx < total_frames:
            ok = cap.grab()
            if not ok:
                break
            if f_idx % stride == 0:
                ok2, frame = cap.retrieve()
                if ok2:
                    chunk.append((f_idx, frame))
                    if len(chunk) >= BATCH_FRAMES:
                        futures.append(pool.submit(_run_chunk, chunk))
                        chunk = []
                        if len(futures) >= 4:
                            for res in futures.pop(0).result():
                                out[res.frame_idx] = res
            f_idx += 1
        if chunk:
            futures.append(pool.submit(_run_chunk, chunk))
        for fut in futures:
            for res in fut.result():
                out[res.frame_idx] = res
    cap.release()
    return out

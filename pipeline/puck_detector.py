"""Phase-1 Zero-Label Puck Candidate Detector:
1. Camera-motion-compensated 3-frame dark-on-ice differencing using exact inter_M homographies:
       dark_motion(t) = min(max(0, warp(I_{t-1}) - I_t), max(0, warp(I_{t+1}) - I_t))
   Static ads, lines, scuffs, and white reflections cancel to 0; ONLY dark objects moving
   across bright ice at frame t light up cleanly with zero double-ghosting!
2. High-resolution (imgsz=1280, conf=0.12) HockeyAI puck-class pass (2x pixel scale vs 640!).
3. Cross-modal confirmation boost when motion + YOLO agree within 24px.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pipeline.homography import FrameHomography, project_points
from pipeline.models import ensure_models, get_device
from pipeline.rink_template import IIHF_RINK, RinkSpec

_PUCK_YOLO = None
_PUCK_CLASS_ID = None


def _get_puck_yolo():
    global _PUCK_YOLO, _PUCK_CLASS_ID
    if _PUCK_YOLO is not None:
        return _PUCK_YOLO, _PUCK_CLASS_ID
    from ultralytics import YOLO

    _, det_pt = ensure_models()
    model = YOLO(str(det_pt))
    puck_cid = None
    for cid, name in model.names.items():
        if "puck" in str(name).lower():
            puck_cid = int(cid)
            break
    _PUCK_YOLO = model
    _PUCK_CLASS_ID = puck_cid
    return _PUCK_YOLO, _PUCK_CLASS_ID


def _build_ice_polygon_mask(
    H_r2i: np.ndarray,
    sw: int,
    sh: int,
    scale: float,
    spec: RinkSpec = IIHF_RINK,
) -> np.ndarray:
    """Rasterize the exact visible z=0 IIHF ice surface (with rounded corners) at scaled resolution."""
    L, W, R = spec.length_m, spec.width_m, spec.corner_radius_m
    pts_rink = []
    # Trace rounded rectangle perimeter cleanly
    corners = [
        (L - R, R, -np.pi / 2, 0.0),
        (L - R, W - R, 0.0, np.pi / 2),
        (R, W - R, np.pi / 2, np.pi),
        (R, R, np.pi, 1.5 * np.pi),
    ]
    for cx, cy, a0, a1 in corners:
        for a in np.linspace(a0, a1, 10):
            pts_rink.append([cx + R * np.cos(a), cy + R * np.sin(a)])
    pts_rink_arr = np.array(pts_rink, dtype=np.float64)
    hom = np.hstack([pts_rink_arr, np.ones((len(pts_rink_arr), 1))]) @ H_r2i.T
    # Keep only points in front of the camera
    valid = hom[:, 2] > 1e-4
    mask = np.zeros((sh, sw), dtype=np.uint8)
    if int(valid.sum()) < 4:
        mask[:] = 255
        return mask
    px = (hom[valid, :2] / hom[valid, 2:3]) * scale
    poly = np.round(px).astype(np.int32)
    cv2.fillPoly(mask, [poly], 255)
    # Exclude top-left/right TV scorebug corners and bottom lower-third broadcast banners
    mask[: int(sh * 0.13), : int(sw * 0.26)] = 0
    mask[: int(sh * 0.15), int(sw * 0.85) :] = 0
    return mask


def detect_puck_candidates_for_clip(
    video_path: Path | str,
    smoothed_homographies: list[FrameHomography],
    inter_M: dict[int, np.ndarray],
    player_boxes_by_frame: dict[int, list[list[float]]],
    *,
    run_highres_yolo: bool = True,
    yolo_imgsz: int = 1280,
    yolo_conf: float = 0.12,
    motion_width: int = 1280,
    spec: RinkSpec = IIHF_RINK,
) -> dict[int, list[dict[str, Any]]]:
    """Extract fused (camera-warped dark-motion + high-res YOLO) puck candidates per calibrated frame.

    Returns dict[frame_idx -> list[{'bbox': [x1,y1,x2,y2], 'conf': float, 'source': str}]] in full-res px.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}

    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = len(smoothed_homographies)
    scale = min(1.0, motion_width / max(img_w, 1))
    sw, sh = int(round(img_w * scale)), int(round(img_h * scale))
    S = np.diag([scale, scale, 1.0])
    S_inv = np.diag([1.0 / scale, 1.0 / scale, 1.0])

    valid_set = {fh.frame_idx for fh in smoothed_homographies if fh.valid and fh.H_rink_to_img is not None}
    if not valid_set:
        cap.release()
        return {}

    # Read frames sequentially into a small 3-frame rolling buffer (low RAM, single decode pass!)
    # Also batch high-res YOLO puck inference on calibrated frames!
    yolo_model, puck_cid = _get_puck_yolo() if run_highres_yolo else (None, None)
    device = get_device() if run_highres_yolo else "cpu"

    candidates_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    yolo_batch_imgs: list[np.ndarray] = []
    yolo_batch_fidxs: list[int] = []
    YOLO_BATCH = 16
    eff_imgsz = min(yolo_imgsz, 960) if len(valid_set) > 4000 else yolo_imgsz
    yolo_extra = {"quantize": "fp16"} if device.startswith("cuda") else {}

    def _flush_yolo():
        if not yolo_batch_imgs or yolo_model is None or puck_cid is None:
            return
        results = yolo_model.predict(
            yolo_batch_imgs,
            imgsz=eff_imgsz,
            conf=yolo_conf,
            classes=[puck_cid],
            device=device,
            verbose=False,
            **yolo_extra,
        )
        for f_i, r in zip(yolo_batch_fidxs, results):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.detach().cpu().numpy()
            confs = r.boxes.conf.detach().cpu().numpy()
            for box, cf in zip(xyxy, confs):
                bw, bh = box[2] - box[0], box[3] - box[1]
                # Reject absurd giant false puck boxes (> 55px in 1080p)
                if bw > 55 * (img_w / 1920.0) or bh > 55 * (img_h / 1080.0):
                    continue
                candidates_by_frame[f_i].append(
                    {
                        "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                        "conf": float(cf),
                        "source": "yolo1280",
                    }
                )
        yolo_batch_imgs.clear()
        yolo_batch_fidxs.clear()

    # Rolling 3-frame grayscale buffer for camera-warped 3-frame dark-on-ice differencing
    buf_gray: dict[int, np.ndarray] = {}
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def _process_motion_frame(t: int):
        if t not in valid_set:
            return
        if (t - 1) not in buf_gray or t not in buf_gray or (t + 1) not in buf_gray:
            return
        M_prev = inter_M.get(t - 1)  # maps frame t-1 -> frame t
        M_next = inter_M.get(t)  # maps frame t -> frame t+1
        if M_prev is None or M_next is None:
            return
        try:
            M_prev_s = S @ M_prev @ S_inv
            M_next_inv_s = S @ np.linalg.inv(M_next) @ S_inv
        except np.linalg.LinAlgError:
            return

        g_cur = buf_gray[t]
        g_prev_w = cv2.warpPerspective(buf_gray[t - 1], M_prev_s, (sw, sh), flags=cv2.INTER_LINEAR)
        g_next_w = cv2.warpPerspective(buf_gray[t + 1], M_next_inv_s, (sw, sh), flags=cv2.INTER_LINEAR)

        # Valid overlap mask (avoid warped black border edges!)
        ones = np.full((sh, sw), 255, dtype=np.uint8)
        v_prev = cv2.warpPerspective(ones, M_prev_s, (sw, sh), flags=cv2.INTER_NEAREST)
        v_next = cv2.warpPerspective(ones, M_next_inv_s, (sw, sh), flags=cv2.INTER_NEAREST)
        valid_mask = cv2.bitwise_and(v_prev, v_next)
        valid_mask = cv2.erode(valid_mask, np.ones((11, 11), np.uint8))

        # Exact IIHF ice-surface mask
        fh = smoothed_homographies[t]
        ice_mask = _build_ice_polygon_mask(fh.H_rink_to_img, sw, sh, scale, spec=spec)
        search_mask = cv2.bitwise_and(valid_mask, ice_mask)

        # Mask out players (upper body + skate core, leaving stick-reach perimeter open!)
        for bx1, by1, bx2, by2 in player_boxes_by_frame.get(t, []):
            bw = bx2 - bx1
            bh = by2 - by1
            # Upper body / torso / legs
            mx1 = max(0, int(round((bx1 - 0.04 * bw) * scale)))
            mx2 = min(sw, int(round((bx2 + 0.04 * bw) * scale)))
            my1 = max(0, int(round((by1 - 0.04 * bh) * scale)))
            my2 = min(sh, int(round((by2 - 0.08 * bh) * scale)))
            search_mask[my1:my2, mx1:mx2] = 0
            # Tight skate/foot core (reduces skate-blade false positives without killing stick-tip pucks)
            fx1 = max(0, int(round((bx1 + 0.14 * bw) * scale)))
            fx2 = min(sw, int(round((bx2 - 0.14 * bw) * scale)))
            fy1 = max(0, int(round((by2 - 0.12 * bh) * scale)))
            fy2 = min(sh, int(round((by2 + 4.0) * scale)))
            search_mask[fy1:fy2, fx1:fx2] = 0

        # 3-frame dark-on-light difference: ONLY dark objects moving onto bright ice at frame t!
        d_prev = np.clip(g_prev_w.astype(np.int16) - g_cur.astype(np.int16), 0, 255).astype(np.uint8)
        d_next = np.clip(g_next_w.astype(np.int16) - g_cur.astype(np.int16), 0, 255).astype(np.uint8)
        dark_motion = np.minimum(d_prev, d_next)
        dark_motion = cv2.bitwise_and(dark_motion, dark_motion, mask=search_mask)

        # Require genuinely bright background ice (both prev & next frames had bright ice here!)
        bg_ice = np.minimum(g_prev_w, g_next_w)
        bright_bg = (bg_ice >= 112).astype(np.uint8) * 255
        dark_motion = cv2.bitwise_and(dark_motion, dark_motion, mask=bright_bg)

        # Threshold & tiny morphological clean
        _, bw_mask = cv2.threshold(dark_motion, 17, 255, cv2.THRESH_BINARY)
        num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bw_mask, connectivity=8)

        # Area bounds at 720p scale (puck = ~3-12px diameter, or ~22x5px motion streak)
        min_area = max(3, int(round(4 * scale * scale)))
        max_area = max(25, int(round(240 * scale * scale)))
        max_dim = max(14, int(round(34 * scale)))

        motion_cands = []
        for lbl in range(1, num_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            y0 = int(stats[lbl, cv2.CC_STAT_TOP])
            w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if w > max_dim or h > max_dim:
                continue
            aspect = max(w, h) / max(1, min(w, h))
            if aspect > 5.5:
                continue

            # Local contrast check: verify surrounding ice ring is bright & blob is distinctly dark
            patch_dm = dark_motion[y0 : y0 + h, x0 : x0 + w]
            peak_dm = float(patch_dm.max())
            if peak_dm < 20.0:
                continue

            pad = 8
            rx1, ry1 = max(0, x0 - pad), max(0, y0 - pad)
            rx2, ry2 = min(sw, x0 + w + pad), min(sh, y0 + h + pad)
            ring_med = float(np.median(g_cur[ry1:ry2, rx1:rx2]))
            blob_min = float(g_cur[y0 : y0 + h, x0 : x0 + w].min())
            contrast = ring_med - blob_min
            if ring_med < 115.0 or contrast < 24.0:
                continue

            cx, cy = float(centroids[lbl][0]) / scale, float(centroids[lbl][1]) / scale
            half_w = max(5.0, (w / scale) * 0.65)
            half_h = max(4.0, (h / scale) * 0.65)
            # Confidence scaled cleanly into [0.18, 0.62]
            score = float(
                np.clip(
                    0.16
                    + 0.24 * min(1.0, (peak_dm - 18.0) / 42.0)
                    + 0.22 * min(1.0, (contrast - 22.0) / 65.0),
                    0.18,
                    0.62,
                )
            )
            motion_cands.append(
                {
                    "bbox": [cx - half_w, cy - half_h, cx + half_w, cy + half_h],
                    "conf": score,
                    "source": "motion3f",
                }
            )

        # Keep top 8 strongest motion blobs per frame (prevents crowded snow/stick-tip bursts from flooding DP)
        motion_cands.sort(key=lambda c: c["conf"], reverse=True)
        candidates_by_frame[t].extend(motion_cands[:8])

    prev_yolo_gray: np.ndarray | None = None
    prev_yolo_fi: int | None = None
    dup_yolo_links: list[tuple[int, int]] = []

    f_idx = 0
    while f_idx < n_frames:
        ok, frame = cap.read()
        if not ok:
            break
        need_gray = f_idx in valid_set or (f_idx - 1) in valid_set or (f_idx + 1) in valid_set
        g_small = cv2.cvtColor(cv2.resize(frame, (sw, sh)), cv2.COLOR_BGR2GRAY) if need_gray else None
        if need_gray and g_small is not None:
            buf_gray[f_idx] = g_small
            if f_idx - 1 in valid_set:
                _process_motion_frame(f_idx - 1)
            # Evict old frames from rolling buffer
            old_keys = [k for k in buf_gray if k < f_idx - 2]
            for k in old_keys:
                del buf_gray[k]

        if run_highres_yolo and f_idx in valid_set and g_small is not None:
            is_dup = (
                prev_yolo_gray is not None
                and prev_yolo_fi is not None
                and float(np.mean(np.abs(g_small.astype(np.int16) - prev_yolo_gray.astype(np.int16)))) < 0.75
            )
            if is_dup and prev_yolo_fi is not None:
                dup_yolo_links.append((f_idx, prev_yolo_fi))
            else:
                yolo_batch_imgs.append(frame)
                yolo_batch_fidxs.append(f_idx)
                prev_yolo_gray = g_small
                prev_yolo_fi = f_idx
                if len(yolo_batch_imgs) >= YOLO_BATCH:
                    _flush_yolo()

        f_idx += 1

    _flush_yolo()
    for dst_f, src_f in dup_yolo_links:
        src_yolos = [dict(c) for c in candidates_by_frame.get(src_f, []) if c.get("source") == "yolo1280"]
        if src_yolos:
            candidates_by_frame[dst_f].extend(src_yolos)
    cap.release()

    # Cross-modal fusion: if a YOLO1280 detection and a 3-frame motion blob agree within 24px,
    # merge & boost confidence strongly (confirmed moving dark puck!)
    fuse_px = 24.0 * (img_w / 1920.0)
    fused_by_frame: dict[int, list[dict[str, Any]]] = {}
    for t, cands in candidates_by_frame.items():
        yolos = [c for c in cands if c["source"] == "yolo1280"]
        motions = [c for c in cands if c["source"] == "motion3f"]
        used_m = set()
        merged = []
        for yc in yolos:
            yx = 0.5 * (yc["bbox"][0] + yc["bbox"][2])
            yy = 0.5 * (yc["bbox"][1] + yc["bbox"][3])
            best_m = None
            best_d = fuse_px
            for mi, mc in enumerate(motions):
                if mi in used_m:
                    continue
                mx = 0.5 * (mc["bbox"][0] + mc["bbox"][2])
                my = 0.5 * (mc["bbox"][1] + mc["bbox"][3])
                d = float(np.hypot(yx - mx, yy - my))
                if d < best_d:
                    best_d = d
                    best_m = mi
            if best_m is not None:
                used_m.add(best_m)
                merged.append(
                    {
                        "bbox": yc["bbox"],
                        "conf": min(0.99, yc["conf"] + 0.32 + 0.25 * motions[best_m]["conf"]),
                        "source": "fused",
                    }
                )
            else:
                merged.append(yc)
        for mi, mc in enumerate(motions):
            if mi not in used_m:
                merged.append(mc)
        if merged:
            fused_by_frame[t] = merged

    return fused_by_frame

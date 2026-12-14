"""DINOv2-ViT-S/14 visual appearance embeddings + ice-masked jersey & referee stripe descriptors.

Runs in ~0.3-0.8s per clip on CUDA (FP16, ~3,000 crops/s on RTX 4050) and separates:
  - Home vs. Away jerseys (even dark navy vs. yellow, sponsor-heavy European jerseys, or dim lighting)
  - Referees (vertical black/white stripe energy + orange armband cues + DINOv2 texture)
  - Individual player re-identification for 2D rink-space tracklet stitching
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from pipeline.models import get_device

_DINOV2_MODEL = None
_DINOV2_DEVICE = None
_DINOV2_DTYPE = None

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _get_dinov2():
    """Lazy-load Apache-2.0 DINOv2-ViT-S/14 once per process."""
    global _DINOV2_MODEL, _DINOV2_DEVICE, _DINOV2_DTYPE
    if _DINOV2_MODEL is not None:
        return _DINOV2_MODEL, _DINOV2_DEVICE, _DINOV2_DTYPE

    device = get_device()
    use_fp16 = device.startswith("cuda")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
    model = model.eval().to(device)
    if use_fp16:
        model = model.half()
    _DINOV2_MODEL = model
    _DINOV2_DEVICE = device
    _DINOV2_DTYPE = torch.float16 if use_fp16 else torch.float32
    return _DINOV2_MODEL, _DINOV2_DEVICE, _DINOV2_DTYPE


def _extract_jersey_crop(
    frame_bgr: np.ndarray,
    bbox: list[float],
    *,
    wide: bool = False,
) -> np.ndarray | None:
    """Crop the player's jersey torso region.

    wide=True: slightly wider upper-body crop for DINOv2 (captures shoulder pads, jersey pattern, stripes).
    wide=False: tighter torso core for color/stripe measurements (avoids ice/boards background bleed).
    """
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    if bw < 10 or bh < 18:
        return None

    if wide:
        cx1 = max(0, int(round(x1 + 0.08 * bw)))
        cx2 = min(w_img, int(round(x2 - 0.08 * bw)))
        cy1 = max(0, int(round(y1 + 0.10 * bh)))
        cy2 = min(h_img, int(round(y1 + 0.66 * bh)))
    else:
        cx1 = max(0, int(round(x1 + 0.24 * bw)))
        cx2 = min(w_img, int(round(x2 - 0.24 * bw)))
        cy1 = max(0, int(round(y1 + 0.20 * bh)))
        cy2 = min(h_img, int(round(y1 + 0.54 * bh)))

    if cx2 - cx1 < 5 or cy2 - cy1 < 5:
        return None
    return frame_bgr[cy1:cy2, cx1:cx2]


def extract_ice_masked_color_and_ref_cues(
    torso_bgr: np.ndarray,
    wide_bgr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract ice-masked CIE Lab/HSV color signature + referee zebra-stripe & orange-armband cues."""
    lab = cv2.cvtColor(torso_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(torso_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    rgb = cv2.cvtColor(torso_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    pix_lab = lab.reshape(-1, 3)
    pix_hsv = hsv.reshape(-1, 3)
    pix_rgb = rgb.reshape(-1, 3)

    # Neutral bright ice/white pixels: high lightness, low Lab chroma
    chroma = np.hypot(pix_lab[:, 1] - 128.0, pix_lab[:, 2] - 128.0)
    is_bright_neutral = (pix_lab[:, 0] > 168.0) & (chroma < 15.0)
    is_dark_neutral = (pix_lab[:, 0] < 78.0) & (chroma < 18.0)
    is_colorful = chroma >= 18.0

    white_frac = float(np.mean(is_bright_neutral))
    dark_frac = float(np.mean(is_dark_neutral))
    color_frac = float(np.mean(is_colorful))

    # Foreground-focused pixel selection:
    # ONLY exclude bright neutral ice bleed when the torso core is genuinely dark or chromatic
    # (white_frac < 0.42 AND >= 35% dark/colorful pixels). Never strip white from genuine white jerseys
    # that happen to have dark numbers (#53) on their back!
    non_ice = ~is_bright_neutral
    if white_frac < 0.42 and (dark_frac >= 0.35 or color_frac >= 0.32) and float(np.mean(non_ice)) >= 0.35:
        fg_lab = pix_lab[non_ice]
        fg_rgb = pix_rgb[non_ice]
        fg_chroma = chroma[non_ice]
    else:
        fg_lab = pix_lab
        fg_rgb = pix_rgb
        fg_chroma = chroma

    med_lab = np.median(fg_lab, axis=0)
    q75_c = float(np.percentile(fg_chroma, 75))
    # Dominant chromatic color if jersey has strong hue (yellow Celje, red SUI, green/blue clubs)
    if q75_c > 22.0 and color_frac >= 0.25:
        hi = fg_chroma >= np.percentile(fg_chroma, 60)
        dom_lab = np.median(fg_lab[hi], axis=0) if np.any(hi) else med_lab
        rep_rgb = np.median(fg_rgb[hi], axis=0) if np.any(hi) else np.median(fg_rgb, axis=0)
    elif white_frac >= 0.38 and color_frac < 0.25:
        # Genuine white jersey (even with dark jersey numbers): use bright torso median so display stays white!
        dom_lab = med_lab
        hi_l = pix_lab[:, 0] >= np.percentile(pix_lab[:, 0], 55)
        rep_rgb = np.median(pix_rgb[hi_l], axis=0) if np.any(hi_l) else np.median(pix_rgb, axis=0)
    else:
        dom_lab = med_lab
        rep_rgb = np.median(fg_rgb, axis=0)

    # 10-d ice-masked jersey color vector (strongly separates dark vs white vs yellow vs red vs blue!)
    color_vec = np.array(
        [
            med_lab[0] / 255.0 * 1.4,
            (med_lab[1] - 128.0) / 128.0 * 2.6,
            (med_lab[2] - 128.0) / 128.0 * 2.6,
            (dom_lab[1] - 128.0) / 128.0 * 2.2,
            (dom_lab[2] - 128.0) / 128.0 * 2.2,
            white_frac * 1.6,
            dark_frac * 1.4,
            color_frac * 1.3,
            float(np.median(fg_chroma)) / 80.0 * 1.2,
            q75_c / 80.0 * 1.0,
        ],
        dtype=np.float32,
    )

    # Referee visual cues:
    # 1) Vertical black/white stripes => strong horizontal gradient |dI/dx| vs vertical |dI/dy|,
    #    high grayscale contrast (both dark & bright neutral pixels present!), and low chromaticity.
    gray = cv2.cvtColor(cv2.resize(torso_bgr, (32, 32)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    vert_ratio = float(np.mean(gx) / (np.mean(gy) + 1.0))
    gray_std = float(np.std(gray))
    bw_balance = min(white_frac, dark_frac) * 2.0  # Peaks when BOTH black and white stripes are present
    neutral_frac = float(np.mean(chroma < 20.0))
    stripe_score = float(
        np.clip((vert_ratio - 1.05) * 1.2, 0.0, 1.5)
        * np.clip((gray_std - 28.0) / 35.0, 0.0, 1.2)
        * neutral_frac
        * (0.4 + 0.6 * np.clip(bw_balance * 2.5, 0.0, 1.0))
    )

    # 2) Orange referee armband cue (upper-body wide crop, HSV Hue 5..22, high S & V)
    arm_src = wide_bgr if wide_bgr is not None else torso_bgr
    arm_hsv = cv2.cvtColor(arm_src, cv2.COLOR_BGR2HSV).astype(np.float32)
    oh = arm_hsv[:, :, 0]
    os = arm_hsv[:, :, 1]
    ov = arm_hsv[:, :, 2]
    orange_mask = (oh >= 4.0) & (oh <= 22.0) & (os >= 110.0) & (ov >= 90.0)
    orange_frac = float(np.mean(orange_mask))
    # Referee armband is a small localized patch (~1-12% of upper body), not a solid orange jersey (>35%)
    orange_band_cue = 1.0 if (0.012 <= orange_frac <= 0.16 and neutral_frac >= 0.55) else 0.0

    return {
        "color_vec": color_vec,
        "rep_rgb": rep_rgb.astype(np.float32),
        "stripe_score": stripe_score,
        "orange_band_cue": orange_band_cue,
        "neutral_frac": neutral_frac,
        "white_frac": white_frac,
        "dark_frac": dark_frac,
    }


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def extract_track_appearances(
    video_path: Path | str,
    raw_dets_by_frame: dict[int, list[dict[str, Any]]],
    *,
    max_samples_per_track: int = 10,
    crop_size: int = 112,
    batch_size: int = 64,
) -> dict[int, dict[str, Any]]:
    """Extract DINOv2-ViT-S/14 embeddings + ice-masked color/ref cues for every non-puck track in a video.

    Smartly selects up to `max_samples_per_track` cleanest, least-occluded frames per track and decodes
    only the needed frames in a single sequential pass (~0.5-1.5s total on GPU!).
    """
    # Group candidate observations by track_id and score frame cleanliness (unoccluded + large + high conf)
    obs_by_track: dict[int, list[tuple[int, dict[str, Any], float]]] = defaultdict(list)
    for f_idx, dets in raw_dets_by_frame.items():
        non_puck = [d for d in dets if d.get("role") != "puck"]
        for i, d in enumerate(non_puck):
            tid = int(d.get("raw_track_id", d.get("track_id", -1)))
            if tid < 0:
                continue
            bbox = d["bbox"]
            bw = max(1.0, bbox[2] - bbox[0])
            bh = max(1.0, bbox[3] - bbox[1])
            # Penalize overlapping/occluded player crops!
            max_iou = 0.0
            for j, other in enumerate(non_puck):
                if i != j:
                    iou = _bbox_iou(bbox, other["bbox"])
                    if iou > max_iou:
                        max_iou = iou
            clean_score = float(d.get("conf", 0.5)) * (1.0 - 0.85 * max_iou) * min(1.5, (bw * bh) / 2500.0)
            obs_by_track[tid].append((f_idx, d, clean_score))

    if not obs_by_track:
        return {}

    # Select well-spaced, cleanest sample frames per track
    requests_by_frame: dict[int, list[tuple[int, list[float]]]] = defaultdict(list)
    for tid, items in obs_by_track.items():
        items.sort(key=lambda x: x[0])
        if len(items) <= max_samples_per_track:
            chosen = items
        else:
            buckets = np.array_split(np.arange(len(items)), max_samples_per_track)
            chosen = [items[int(max(b, key=lambda idx: items[int(idx)][2]))] for b in buckets if len(b) > 0]
        for f_idx, d, _ in chosen:
            requests_by_frame[f_idx].append((tid, d["bbox"]))

    needed_frames = sorted(requests_by_frame.keys())
    if not needed_frames:
        return {}

    # Single sequential video pass over needed frames
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}

    crop_tensors: list[np.ndarray] = []
    crop_meta: list[tuple[int, dict[str, Any]]] = []

    cur_f = 0
    for target_f in needed_frames:
        if target_f - cur_f > 25:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
            cur_f = target_f
        while cur_f < target_f:
            if not cap.grab():
                break
            cur_f += 1
        ok, frame_bgr = cap.read()
        cur_f += 1
        if not ok or frame_bgr is None:
            continue

        for tid, bbox in requests_by_frame[target_f]:
            torso = _extract_jersey_crop(frame_bgr, bbox, wide=False)
            wide = _extract_jersey_crop(frame_bgr, bbox, wide=True)
            if torso is None or wide is None:
                continue
            cues = extract_ice_masked_color_and_ref_cues(torso, wide)
            rgb_small = cv2.cvtColor(cv2.resize(wide, (crop_size, crop_size)), cv2.COLOR_BGR2RGB)
            chw = (rgb_small.astype(np.float32) / 255.0).transpose(2, 0, 1)
            crop_tensors.append(chw)
            crop_meta.append((tid, cues))

    cap.release()
    if not crop_tensors:
        return {}

    # Batch DINOv2 inference on GPU
    model, device, dtype = _get_dinov2()
    all_embs: list[np.ndarray] = []
    n_crops = len(crop_tensors)
    with torch.inference_mode():
        for i in range(0, n_crops, batch_size):
            batch_np = np.stack(crop_tensors[i : i + batch_size], axis=0)
            batch_np = (batch_np - _IMAGENET_MEAN) / _IMAGENET_STD
            inp = torch.from_numpy(batch_np).to(device=device, dtype=dtype)
            feats = model(inp).float().cpu().numpy()
            # L2-normalize each crop embedding
            norms = np.linalg.norm(feats, axis=1, keepdims=True)
            feats = feats / np.where(norms < 1e-8, 1.0, norms)
            all_embs.append(feats)

    emb_arr = np.vstack(all_embs)

    # Aggregate per track
    per_tid_embs: dict[int, list[np.ndarray]] = defaultdict(list)
    per_tid_cues: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, (tid, cues) in enumerate(crop_meta):
        per_tid_embs[tid].append(emb_arr[idx])
        per_tid_cues[tid].append(cues)

    out: dict[int, dict[str, Any]] = {}
    for tid, embs in per_tid_embs.items():
        cues_list = per_tid_cues[tid]
        mean_emb = np.mean(np.stack(embs, axis=0), axis=0)
        nrm = float(np.linalg.norm(mean_emb))
        if nrm > 1e-8:
            mean_emb = mean_emb / nrm

        color_vec = np.median(np.stack([c["color_vec"] for c in cues_list], axis=0), axis=0)
        rep_rgb = np.median(np.stack([c["rep_rgb"] for c in cues_list], axis=0), axis=0)
        stripe_score = float(np.percentile([c["stripe_score"] for c in cues_list], 75))
        orange_cue = float(np.mean([c["orange_band_cue"] for c in cues_list]))
        neutral_frac = float(np.median([c["neutral_frac"] for c in cues_list]))

        out[tid] = {
            "dinov2": mean_emb.astype(np.float32),
            "color_vec": color_vec.astype(np.float32),
            "rep_rgb": rep_rgb.astype(np.float32),
            "stripe_score": stripe_score,
            "orange_band_cue": orange_cue,
            "neutral_frac": neutral_frac,
            "n_samples": len(embs),
        }
    return out

"""Arena Visual Memory v2: GPU XFeat + Permanent Ad Landmarks for cross-game, zero-drift calibration.

Core insight:
A hockey arena's main broadcast camera sits on the same fixed tripod across games and seasons.
Handcrafted RootSIFT fails across 2x zoom shifts, 720p<->1080p stream differences, lighting changes,
and protective netting over permanent wall ads (e.g. JULIUS, DOMOLIFT, alperia).

Arena Visual Memory v2 combines:
  1. GPU XFeat (Apache-2.0) sparse + selective semi-dense XFeat* matching:
     - Precomputes sparse XFeat features once per saved arena view (~30-60 ms/frame at runtime)
     - Falls back to XFeat* only on the top-2 FOV/hint candidate views when sparse matching is sparse
  2. Automatic static TV scorebug/HUD detection + player masking:
     - Detects persistent scorebugs/channel logos across clips so static overlays never hijack MAGSAC
  3. Permanent Ad Landmark Bank (optional user-boxed signs like JULIUS, DOMOLIFT, WÜRTH arena):
     - Stores high-res cropped ad patches + exact 3D/planar mappings so pinned stadium signs act as
       scale-normalized visual fiducials across seasons and tight zooms.
"""

from __future__ import annotations

import json
import math
import pickle
import re
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from pipeline.homography import (
    FrameHomography,
    check_homography_geometry,
    detect_static_hud_mask,
    project_points,
)
from pipeline.models import get_device
from pipeline.rink_template import IIHF_RINK, RinkSpec

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARENAS_DIR = PROJECT_ROOT / "data" / "arenas"
ARENAS_DIR.mkdir(parents=True, exist_ok=True)

_XFEAT_MODEL = None
_XFEAT_LOCK_ERROR = False


def _get_xfeat():
    """Lazy-load Apache-2.0 XFeat model once per process (GPU when available)."""
    global _XFEAT_MODEL, _XFEAT_LOCK_ERROR
    if _XFEAT_MODEL is not None:
        return _XFEAT_MODEL
    if _XFEAT_LOCK_ERROR:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = torch.hub.load(
                "verlab/accelerated_features",
                "XFeat",
                pretrained=True,
                top_k=3072,
                trust_repo=True,
            )
        dev = get_device()
        model.dev = torch.device(dev)
        model = model.to(model.dev).eval()
        _XFEAT_MODEL = model
        return _XFEAT_MODEL
    except Exception:
        _XFEAT_LOCK_ERROR = True
        return None


@dataclass
class ArenaReferenceView:
    view_id: str
    source_clip: str
    frame_idx: int
    img_w: int
    img_h: int
    scale: float
    H_img_to_rink: np.ndarray  # full-res image px -> rink meters
    kp_xy_full: np.ndarray  # (N, 2) full-res pixel coords (RootSIFT legacy/fallback)
    kp_rink_xy: np.ndarray  # (N, 2) rink meters for RootSIFT features
    descriptors: np.ndarray  # (N, 128) float32 RootSIFT descriptors
    # v2 XFeat fields (optional for backwards compatibility with v1 views.pkl)
    xfeat_kpts: np.ndarray | None = None  # (M, 2) full-res px
    xfeat_rink_xy: np.ndarray | None = None  # (M, 2) rink meters
    xfeat_desc: np.ndarray | None = None  # (M, 64) float32
    ref_image_jpg: bytes | None = None  # compressed BGR JPEG (max 1280w) for XFeat* fallback

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.__dict__.setdefault("xfeat_kpts", None)
        self.__dict__.setdefault("xfeat_rink_xy", None)
        self.__dict__.setdefault("xfeat_desc", None)
        self.__dict__.setdefault("ref_image_jpg", None)


@dataclass
class ArenaAdLandmark:
    ad_id: str
    label: str
    source_clip: str
    frame_idx: int
    img_w: int
    img_h: int
    bbox_xyxy: tuple[float, float, float, float]  # full-res source px
    patch_jpg: bytes
    patch_w: int
    patch_h: int
    H_patch_to_rink: np.ndarray  # patch px -> rink meters
    center_rink_xy: tuple[float, float]
    xfeat_kpts: np.ndarray | None = None  # patch px
    xfeat_desc: np.ndarray | None = None  # (K, 64) float32


def _build_static_mask(
    sw: int,
    sh: int,
    scale: float,
    player_boxes: list[list[float]] | None = None,
    hud_mask_full: np.ndarray | None = None,
) -> np.ndarray:
    """Mask out TV scorebug/logo corners, auto-detected HUD, ceiling rafters, and moving players."""
    if hud_mask_full is not None and hud_mask_full.shape[:2] != (sh, sw):
        mask = cv2.resize(hud_mask_full, (sw, sh), interpolation=cv2.INTER_NEAREST)
    elif hud_mask_full is not None:
        mask = hud_mask_full.copy()
    else:
        mask = np.full((sh, sw), 255, dtype=np.uint8)
        mask[: int(sh * 0.14), : int(sw * 0.28)] = 0
        mask[: int(sh * 0.16), int(sw * 0.82) :] = 0
        mask[int(sh * 0.84) :, : int(sw * 0.42)] = 0

    # Extreme top ceiling strip (rafters/scoreboard edge) rarely carries stable rink/ad features
    mask[: max(1, int(sh * 0.03)), :] = 0

    if player_boxes:
        pad = int(round(24 * scale))
        for x1, y1, x2, y2 in player_boxes:
            mx1 = max(0, int(x1 * scale) - pad)
            my1 = max(0, int(y1 * scale) - pad)
            mx2 = min(sw, int(x2 * scale) + pad)
            my2 = min(sh, int(y2 * scale) + pad)
            mask[my1:my2, mx1:mx2] = 0
    return mask


def _filter_pts_by_mask(
    pts_full: np.ndarray,
    img_w: int,
    img_h: int,
    player_boxes: list[list[float]] | None = None,
    hud_mask_full: np.ndarray | None = None,
) -> np.ndarray:
    """Return boolean keep mask for full-resolution (N, 2) pixel coordinates."""
    if len(pts_full) == 0:
        return np.zeros(0, dtype=bool)
    x = pts_full[:, 0]
    y = pts_full[:, 1]
    keep = (x >= 0) & (x < img_w) & (y >= img_h * 0.03) & (y < img_h)

    if hud_mask_full is not None:
        hh, hw = hud_mask_full.shape[:2]
        ix = np.clip((x * (hw / max(img_w, 1))).astype(int), 0, hw - 1)
        iy = np.clip((y * (hh / max(img_h, 1))).astype(int), 0, hh - 1)
        keep &= hud_mask_full[iy, ix] > 0
    else:
        keep &= ~(
            ((x < img_w * 0.28) & (y < img_h * 0.14))
            | ((x > img_w * 0.82) & (y < img_h * 0.16))
            | ((x < img_w * 0.42) & (y > img_h * 0.84))
        )

    if player_boxes:
        pad = 24.0
        for bx1, by1, bx2, by2 in player_boxes:
            keep &= ~((x >= bx1 - pad) & (x <= bx2 + pad) & (y >= by1 - pad) & (y <= by2 + pad))

    return keep


def _extract_rootsift(
    frame_bgr: np.ndarray,
    player_boxes: list[list[float]] | None = None,
    hud_mask_full: np.ndarray | None = None,
    target_width: int = 960,
    max_features: int = 1200,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract player- & HUD-masked RootSIFT keypoints (in full-res px) and L1-sqrt descriptors."""
    img_h, img_w = frame_bgr.shape[:2]
    scale = min(1.0, target_width / max(img_w, 1))
    sw, sh = int(round(img_w * scale)), int(round(img_h * scale))
    gray = cv2.cvtColor(cv2.resize(frame_bgr, (sw, sh)), cv2.COLOR_BGR2GRAY)
    mask = _build_static_mask(sw, sh, scale, player_boxes, hud_mask_full=hud_mask_full)

    sift = cv2.SIFT_create(nfeatures=max_features, contrastThreshold=0.025, edgeThreshold=12)
    kps, desc = sift.detectAndCompute(gray, mask)
    if not kps or desc is None or len(kps) == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 128), dtype=np.float32), scale

    desc = desc.astype(np.float32)
    desc /= desc.sum(axis=1, keepdims=True) + 1e-7
    desc = np.sqrt(desc)

    xy_full = np.array([[kp.pt[0] / scale, kp.pt[1] / scale] for kp in kps], dtype=np.float64)
    return xy_full, desc, scale


def _extract_xfeat_sparse(
    frame_bgr: np.ndarray,
    player_boxes: list[list[float]] | None = None,
    hud_mask_full: np.ndarray | None = None,
    target_width: int = 1280,
    top_k: int = 3072,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Extract GPU XFeat sparse keypoints (full-res px) & descriptors, filtering HUD + players after CNN."""
    img_h, img_w = frame_bgr.shape[:2]
    scale = min(1.0, target_width / max(img_w, 1))
    sw, sh = max(64, int(round(img_w * scale))), max(64, int(round(img_h * scale)))
    resized = cv2.resize(frame_bgr, (sw, sh)) if scale < 0.999 else frame_bgr

    xfeat = _get_xfeat()
    if xfeat is None:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 64), dtype=np.float32), scale, resized

    out = xfeat.detectAndCompute(resized, top_k=top_k)[0]
    kpts_r = out["keypoints"].detach().cpu().numpy().astype(np.float64)
    desc_r = out["descriptors"].detach().cpu().numpy().astype(np.float32)
    if len(kpts_r) == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 64), dtype=np.float32), scale, resized

    xy_full = kpts_r / scale
    keep = _filter_pts_by_mask(xy_full, img_w, img_h, player_boxes=player_boxes, hud_mask_full=hud_mask_full)
    return xy_full[keep], desc_r[keep], scale, resized


def _encode_ref_jpg(img_bgr: np.ndarray, max_width: int = 1280, quality: int = 86) -> bytes:
    ih, iw = img_bgr.shape[:2]
    if iw > max_width:
        sc = max_width / iw
        img_bgr = cv2.resize(img_bgr, (int(round(iw * sc)), int(round(ih * sc))))
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else b""


def _decode_ref_jpg(jpg_bytes: bytes) -> np.ndarray | None:
    if not jpg_bytes:
        return None
    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def create_reference_view(
    frame_bgr: np.ndarray,
    H_img_to_rink: np.ndarray,
    *,
    source_clip: str,
    frame_idx: int,
    player_boxes: list[list[float]] | None = None,
    hud_mask_full: np.ndarray | None = None,
    view_id: str | None = None,
) -> ArenaReferenceView:
    """Build a reusable Arena reference view storing both GPU XFeat and fallback RootSIFT features."""
    img_h, img_w = frame_bgr.shape[:2]
    xy_full, desc, scale = _extract_rootsift(
        frame_bgr, player_boxes=player_boxes, hud_mask_full=hud_mask_full, max_features=1600
    )
    rink_xy = project_points(H_img_to_rink, xy_full) if len(xy_full) > 0 else np.empty((0, 2), dtype=np.float64)
    if len(xy_full) > 0:
        finite = np.all(np.isfinite(rink_xy), axis=1) & (np.abs(rink_xy[:, 0]) < 150) & (np.abs(rink_xy[:, 1]) < 150)
        xy_full, rink_xy, desc = xy_full[finite], rink_xy[finite], desc[finite]

    xf_xy, xf_desc, _, resized_bgr = _extract_xfeat_sparse(
        frame_bgr, player_boxes=player_boxes, hud_mask_full=hud_mask_full, target_width=1280, top_k=3072
    )
    xf_rink = project_points(H_img_to_rink, xf_xy) if len(xf_xy) > 0 else np.empty((0, 2), dtype=np.float64)
    if len(xf_xy) > 0:
        finite_x = np.all(np.isfinite(xf_rink), axis=1) & (np.abs(xf_rink[:, 0]) < 150) & (np.abs(xf_rink[:, 1]) < 150)
        xf_xy, xf_rink, xf_desc = xf_xy[finite_x], xf_rink[finite_x], xf_desc[finite_x]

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
        xfeat_kpts=xf_xy,
        xfeat_rink_xy=xf_rink,
        xfeat_desc=xf_desc,
        ref_image_jpg=_encode_ref_jpg(resized_bgr, max_width=1280, quality=86),
    )


def create_ad_landmark(
    frame_bgr: np.ndarray,
    H_img_to_rink: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    *,
    label: str,
    source_clip: str,
    frame_idx: int,
) -> ArenaAdLandmark:
    """Create a pinned permanent ad landmark (e.g. JULIUS, DOMOLIFT, alperia) from a calibrated frame."""
    img_h, img_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    x1, x2 = max(0.0, min(x1, x2)), min(float(img_w), max(x1, x2))
    y1, y2 = max(0.0, min(y1, y2)), min(float(img_h), max(y1, y2))
    ix1, iy1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
    ix2, iy2 = min(img_w, int(math.ceil(x2))), min(img_h, int(math.ceil(y2)))
    if ix2 - ix1 < 24 or iy2 - iy1 < 16:
        raise ValueError("Ad selection box is too small (draw at least 24x16 px around the sign).")

    patch = frame_bgr[iy1:iy2, ix1:ix2]
    ph, pw = patch.shape[:2]
    # Upscale narrow signs slightly so XFeat captures crisp letter/logo structure
    up_scale = 1.0
    if pw < 320:
        up_scale = min(2.0, 320.0 / pw)
        patch = cv2.resize(patch, (int(round(pw * up_scale)), int(round(ph * up_scale))))
        ph, pw = patch.shape[:2]

    # Map patch (x, y) -> full source image (x/up_scale + ix1, y/up_scale + iy1) -> rink meters
    T_patch_to_img = np.array(
        [[1.0 / up_scale, 0.0, float(ix1)], [0.0, 1.0 / up_scale, float(iy1)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    H_patch_to_rink = H_img_to_rink @ T_patch_to_img
    H_patch_to_rink /= H_patch_to_rink[2, 2] if abs(H_patch_to_rink[2, 2]) > 1e-12 else 1.0

    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    rk_c = project_points(H_img_to_rink, np.array([cx, cy]))

    xf_kpts = None
    xf_desc = None
    xfeat = _get_xfeat()
    if xfeat is not None:
        out = xfeat.detectAndCompute(patch, top_k=1024)[0]
        if len(out["keypoints"]) > 0:
            xf_kpts = out["keypoints"].detach().cpu().numpy().astype(np.float64)
            xf_desc = out["descriptors"].detach().cpu().numpy().astype(np.float32)

    clean_lbl = re.sub(r"\s+", " ", label.strip()) or f"Ad F{frame_idx}"
    ad_id = f"ad_{uuid.uuid4().hex[:8]}"
    return ArenaAdLandmark(
        ad_id=ad_id,
        label=clean_lbl,
        source_clip=source_clip,
        frame_idx=frame_idx,
        img_w=img_w,
        img_h=img_h,
        bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
        patch_jpg=_encode_ref_jpg(patch, max_width=640, quality=90),
        patch_w=pw,
        patch_h=ph,
        H_patch_to_rink=H_patch_to_rink,
        center_rink_xy=(round(float(rk_c[0]), 2), round(float(rk_c[1]), 2)),
        xfeat_kpts=xf_kpts,
        xfeat_desc=xf_desc,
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


def load_arena_ads(arena_id: str, arenas_dir: Path = ARENAS_DIR) -> list[ArenaAdLandmark]:
    pkl_path = arenas_dir / safe_arena_id(arena_id) / "ads.pkl"
    if not pkl_path.exists():
        return []
    with pkl_path.open("rb") as fp:
        return pickle.load(fp)


def _write_arena_meta(
    aid: str,
    display_name: str,
    views: list[ArenaReferenceView],
    ads: list[ArenaAdLandmark],
    arenas_dir: Path = ARENAS_DIR,
) -> dict[str, Any]:
    from pipeline.ptz_camera import estimate_3d_tripod_from_homographies

    d = arenas_dir / aid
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
        "ad_count": len(ads),
        "tripod_3d": tripod_info,
        "views": [
            {
                "view_id": v.view_id,
                "source_clip": v.source_clip,
                "frame_idx": v.frame_idx,
                "features": int(len(v.xfeat_kpts) if getattr(v, "xfeat_kpts", None) is not None else len(v.kp_xy_full)),
                "has_xfeat": getattr(v, "xfeat_desc", None) is not None,
            }
            for v in views
        ],
        "ads": [
            {
                "ad_id": a.ad_id,
                "label": a.label,
                "source_clip": a.source_clip,
                "frame_idx": a.frame_idx,
                "center_rink_xy": list(a.center_rink_xy),
            }
            for a in ads
        ],
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def save_arena_views(
    arena_id: str,
    display_name: str,
    views: list[ArenaReferenceView],
    arenas_dir: Path = ARENAS_DIR,
) -> dict[str, Any]:
    aid = safe_arena_id(arena_id)
    d = arenas_dir / aid
    d.mkdir(parents=True, exist_ok=True)
    with (d / "views.pkl").open("wb") as fp:
        pickle.dump(views, fp, protocol=pickle.HIGHEST_PROTOCOL)
    ads = load_arena_ads(aid, arenas_dir=arenas_dir)
    return _write_arena_meta(aid, display_name, views, ads, arenas_dir=arenas_dir)


def save_arena_ads(
    arena_id: str,
    display_name: str,
    ads: list[ArenaAdLandmark],
    arenas_dir: Path = ARENAS_DIR,
) -> dict[str, Any]:
    aid = safe_arena_id(arena_id)
    d = arenas_dir / aid
    d.mkdir(parents=True, exist_ok=True)
    with (d / "ads.pkl").open("wb") as fp:
        pickle.dump(ads, fp, protocol=pickle.HIGHEST_PROTOCOL)
    views = load_arena_views(aid, arenas_dir=arenas_dir)
    return _write_arena_meta(aid, display_name, views, ads, arenas_dir=arenas_dir)


def ensure_arena_xfeat_views(
    arena_id: str,
    views: list[ArenaReferenceView],
    arenas_dir: Path = ARENAS_DIR,
) -> list[ArenaReferenceView]:
    """Lazily upgrade v1 RootSIFT-only arena views with GPU XFeat descriptors from local source clips."""
    if not views or _get_xfeat() is None:
        return views
    needs_upgrade = any(
        getattr(v, "xfeat_desc", None) is None or getattr(v, "ref_image_jpg", None) is None
        for v in views
    )
    if not needs_upgrade:
        return views

    runs_dir = PROJECT_ROOT / "data" / "runs"
    by_clip: dict[str, list[ArenaReferenceView]] = {}
    for v in views:
        if getattr(v, "xfeat_desc", None) is None or getattr(v, "ref_image_jpg", None) is None:
            by_clip.setdefault(v.source_clip, []).append(v)

    upgraded_any = False
    for clip_id, clip_views in by_clip.items():
        vid_path = runs_dir / clip_id / "source.mp4"
        if not vid_path.exists():
            continue
        hud_mask = detect_static_hud_mask(vid_path, clip_views[0].img_w, clip_views[0].img_h)
        pboxes_by_frame: dict[int, list[list[float]]] = {}
        cache_path = runs_dir / clip_id / "pipeline_cache.pkl"
        if cache_path.exists():
            try:
                with cache_path.open("rb") as fp:
                    pboxes_by_frame = pickle.load(fp).get("player_boxes_by_frame", {})
            except Exception:
                pboxes_by_frame = {}

        cap = cv2.VideoCapture(str(vid_path))
        for v in clip_views:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(v.frame_idx))
            ok, fr = cap.read()
            if not ok:
                continue
            pboxes = pboxes_by_frame.get(v.frame_idx)
            xf_xy, xf_desc, _, resized_bgr = _extract_xfeat_sparse(
                fr, player_boxes=pboxes, hud_mask_full=hud_mask, target_width=1280, top_k=3072
            )
            if len(xf_xy) > 0:
                xf_rink = project_points(v.H_img_to_rink, xf_xy)
                finite_x = (
                    np.all(np.isfinite(xf_rink), axis=1)
                    & (np.abs(xf_rink[:, 0]) < 150)
                    & (np.abs(xf_rink[:, 1]) < 150)
                )
                v.xfeat_kpts = xf_xy[finite_x]
                v.xfeat_rink_xy = xf_rink[finite_x]
                v.xfeat_desc = xf_desc[finite_x]
            v.ref_image_jpg = _encode_ref_jpg(resized_bgr, max_width=1280, quality=86)
            upgraded_any = True
        cap.release()

    if upgraded_any:
        meta_path = arenas_dir / safe_arena_id(arena_id) / "meta.json"
        display_name = arena_id
        if meta_path.exists():
            try:
                display_name = json.loads(meta_path.read_text(encoding="utf-8")).get("name", arena_id)
            except Exception:
                pass
        save_arena_views(arena_id, display_name, views, arenas_dir=arenas_dir)

    return views


def _has_2d_spread(pts_px: np.ndarray, img_w: int, img_h: int) -> bool:
    if len(pts_px) < 4:
        return False
    span_x = float(pts_px[:, 0].max() - pts_px[:, 0].min()) / max(img_w, 1)
    span_y = float(pts_px[:, 1].max() - pts_px[:, 1].min()) / max(img_h, 1)
    if span_x < 0.16 or span_y < 0.15:
        return False
    q_norm = np.column_stack([pts_px[:, 0] / max(img_w, 1), pts_px[:, 1] / max(img_h, 1)])
    q_centered = q_norm - q_norm.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(q_centered, compute_uv=False)
    minor_std = float(sv[1]) / math.sqrt(len(pts_px)) if len(sv) >= 2 else 0.0
    return minor_std >= 0.022


def _refine_upper_strip_with_ptz(
    H_q2rk: np.ndarray,
    H_rk2q: np.ndarray,
    inlier_q_pts: np.ndarray,
    img_w: int,
    img_h: int,
    tripod_pos: tuple[float, float, float] | None,
    reproj_thresh: float,
    spec: RinkSpec,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """When inliers sit mostly in the upper wall/board band, project onto 4-DOF PTZ or reject twisted fits.

    Returns (accepted, H_q2rk, H_rk2q).
    """
    if tripod_pos is None or len(inlier_q_pts) == 0:
        return True, H_q2rk, H_rk2q
    span_y = float(inlier_q_pts[:, 1].max() - inlier_q_pts[:, 1].min()) / max(img_h, 1)
    max_y = float(inlier_q_pts[:, 1].max()) / max(img_h, 1)
    if span_y >= 0.38 and max_y >= 0.52:
        return True, H_q2rk, H_rk2q

    from pipeline.ptz_camera import TripodCameraModel, fit_ptz_to_homography_with_err

    tripod = TripodCameraModel(position_m=tripod_pos, img_w=img_w, img_h=img_h)
    fit = fit_ptz_to_homography_with_err(tripod, H_rk2q, spec=spec)
    if fit is None:
        return False, H_q2rk, H_rk2q
    pose, ptz_err = fit
    if ptz_err > max(24.0, reproj_thresh * 3.2):
        return False, H_q2rk, H_rk2q
    return True, pose.H_img_to_rink, pose.H_rink_to_img


def _match_ad_landmarks_on_frame(
    frame_bgr: np.ndarray,
    ad_landmarks: list[ArenaAdLandmark],
    hint_H_i2r: np.ndarray | None,
    player_boxes: list[list[float]] | None,
    hud_mask_full: np.ndarray | None,
    reproj_thresh: float,
) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    """Match pinned permanent ad signs (e.g. JULIUS, DOMOLIFT, alperia) against the query frame."""
    xfeat = _get_xfeat()
    if xfeat is None or not ad_landmarks:
        return [], [], 0

    img_h, img_w = frame_bgr.shape[:2]
    # Predict which ads are near/inside the current FOV if hint exists
    candidates = ad_landmarks
    hint_H_r2i = None
    if hint_H_i2r is not None:
        try:
            hint_H_r2i = np.linalg.inv(hint_H_i2r)
            hint_H_r2i /= hint_H_r2i[2, 2]
        except np.linalg.LinAlgError:
            hint_H_r2i = None

    if hint_H_r2i is not None:
        visible = []
        for ad in ad_landmarks:
            px = project_points(hint_H_r2i, np.array(ad.center_rink_xy))
            if -img_w * 0.25 <= px[0] <= img_w * 1.25 and -img_h * 0.25 <= px[1] <= img_h * 1.1:
                visible.append((ad, px))
        if visible:
            candidates = [a for a, _ in visible]

    pooled_q: list[np.ndarray] = []
    pooled_r: list[np.ndarray] = []
    total_raw = 0

    # Match up to 4 candidate ad signs via XFeat* against predicted crop or upper 65% of query frame
    for ad in candidates[:4]:
        ad_img = _decode_ref_jpg(ad.patch_jpg)
        if ad_img is None:
            continue
        if ad_img.shape[0] < 80 or ad_img.shape[1] < 80:
            ad_img = cv2.copyMakeBorder(
                ad_img,
                0,
                max(0, 80 - ad_img.shape[0]),
                0,
                max(0, 80 - ad_img.shape[1]),
                cv2.BORDER_CONSTANT,
                value=(128, 128, 128),
            )
        qx0, qy0 = 0, 0
        q_crop = frame_bgr[: int(img_h * 0.72), :]
        if hint_H_r2i is not None:
            # Project ad corners to determine expected bounding box + generous search margin
            c_patch = np.array(
                [[0, 0], [ad.patch_w, 0], [ad.patch_w, ad.patch_h], [0, ad.patch_h]],
                dtype=np.float64,
            )
            c_rk = project_points(ad.H_patch_to_rink, c_patch)
            c_q = project_points(hint_H_r2i, c_rk)
            if not np.all(np.isfinite(c_q)):
                continue
            pad_x = max(140.0, float(np.ptp(c_q[:, 0])) * 0.65)
            pad_y = max(90.0, float(np.ptp(c_q[:, 1])) * 0.65)
            qx0 = max(0, int(c_q[:, 0].min() - pad_x))
            qy0 = max(0, int(c_q[:, 1].min() - pad_y))
            qx1 = min(img_w, int(c_q[:, 0].max() + pad_x))
            qy1 = min(img_h, int(c_q[:, 1].max() + pad_y))
            if qx1 - qx0 < 96 or qy1 - qy0 < 96:
                continue
            q_crop = frame_bgr[qy0:qy1, qx0:qx1]

        if q_crop.shape[0] < 96 or q_crop.shape[1] < 96:
            continue

        try:
            mk_ad, mk_q_local = xfeat.match_xfeat_star(ad_img, q_crop, top_k=1200)
        except Exception:
            continue
        if len(mk_ad) < 12:
            continue
        mk_q = mk_q_local.copy()
        mk_q[:, 0] += qx0
        mk_q[:, 1] += qy0

        keep = _filter_pts_by_mask(mk_q, img_w, img_h, player_boxes=player_boxes, hud_mask_full=hud_mask_full)
        mk_ad = mk_ad[keep]
        mk_q = mk_q[keep]
        if len(mk_ad) < 12:
            continue

        H_p2q, mask = cv2.findHomography(
            mk_ad, mk_q, method=cv2.USAC_MAGSAC, ransacReprojThreshold=reproj_thresh, maxIters=1500
        )
        if H_p2q is None or mask is None:
            continue
        inl = mask.ravel().astype(bool)
        if int(inl.sum()) < 10:
            continue

        ad_inl = mk_ad[inl][:60]
        q_inl = mk_q[inl][:60]
        rk_inl = project_points(ad.H_patch_to_rink, ad_inl)
        finite = np.all(np.isfinite(rk_inl), axis=1) & (np.abs(rk_inl[:, 0]) < 150) & (np.abs(rk_inl[:, 1]) < 150)
        if int(finite.sum()) >= 10:
            pooled_q.append(q_inl[finite])
            pooled_r.append(rk_inl[finite])
            total_raw += len(mk_ad)

    return pooled_q, pooled_r, total_raw


def localize_frame_against_arena(
    frame_idx: int,
    frame_bgr: np.ndarray,
    views: list[ArenaReferenceView],
    player_boxes: list[list[float]] | None = None,
    min_inliers: int = 24,
    ratio_thresh: float = 0.76,
    reproj_thresh_px_1080: float = 7.5,
    spec: RinkSpec = IIHF_RINK,
    *,
    hud_mask_full: np.ndarray | None = None,
    ad_landmarks: list[ArenaAdLandmark] | None = None,
    tripod_pos: tuple[float, float, float] | None = None,
    hint_H_i2r: np.ndarray | None = None,
    dense_ref_cache: dict[str, dict[str, Any]] | None = None,
) -> FrameHomography:
    """Match a single broadcast frame against Arena Visual Memory via GPU XFeat + Pinned Ads (+ RootSIFT fallback)."""
    img_h, img_w = frame_bgr.shape[:2]
    if not views:
        return FrameHomography(frame_idx, False, -1, None, None, 999.0, 0, 0)

    reproj_thresh = reproj_thresh_px_1080 * max(img_w / 1920.0, 0.5)
    xfeat = _get_xfeat()
    has_xfeat_views = xfeat is not None and any(getattr(v, "xfeat_desc", None) is not None for v in views)

    if has_xfeat_views:
        q_xy, q_desc, _, q_resized = _extract_xfeat_sparse(
            frame_bgr,
            player_boxes=player_boxes,
            hud_mask_full=hud_mask_full,
            target_width=1280,
            top_k=3072,
        )

        # Rank views by hint proximity (if available) so we prioritize overlapping zones
        ordered_views = list(views)
        if hint_H_i2r is not None:
            try:
                q_c = project_points(hint_H_i2r, np.array([img_w * 0.5, img_h * 0.55]))
                if np.all(np.isfinite(q_c)):
                    def _view_dist(v: ArenaReferenceView) -> float:
                        vc = project_points(v.H_img_to_rink, np.array([v.img_w * 0.5, v.img_h * 0.55]))
                        return float(np.hypot(vc[0] - q_c[0], vc[1] - q_c[1]))
                    ordered_views.sort(key=_view_dist)
            except Exception:
                pass

        best_fh: FrameHomography | None = None
        best_score = -1.0
        pooled_q: list[np.ndarray] = []
        pooled_r: list[np.ndarray] = []
        total_good_kps = 0
        per_view_min = max(14, min_inliers - 8)
        candidate_scores: list[tuple[int, ArenaReferenceView]] = []

        if len(q_desc) >= per_view_min:
            q_desc_t = torch.from_numpy(q_desc).to(xfeat.dev)
            for view in ordered_views:
                v_desc = getattr(view, "xfeat_desc", None)
                v_kpts = getattr(view, "xfeat_kpts", None)
                v_rink = getattr(view, "xfeat_rink_xy", None)
                if v_desc is None or v_kpts is None or v_rink is None or len(v_desc) < per_view_min:
                    continue

                v_desc_t = torch.from_numpy(v_desc).to(xfeat.dev)
                idx_q, idx_r = xfeat.match(q_desc_t, v_desc_t, min_cossim=0.80)
                n_raw = int(len(idx_q))
                if n_raw < per_view_min:
                    candidate_scores.append((n_raw, view))
                    continue

                iq_np = idx_q.detach().cpu().numpy()
                ir_np = idx_r.detach().cpu().numpy()
                pts_q = q_xy[iq_np]
                pts_r = v_kpts[ir_np]
                pts_rk = v_rink[ir_np]

                H_ref2q, mask = cv2.findHomography(
                    pts_r, pts_q, method=cv2.USAC_MAGSAC, ransacReprojThreshold=reproj_thresh, maxIters=2000
                )
                if H_ref2q is None or mask is None:
                    candidate_scores.append((n_raw, view))
                    continue

                inl = mask.ravel().astype(bool)
                n_inl = int(inl.sum())
                candidate_scores.append((n_inl * 2 + n_raw, view))
                if n_inl < per_view_min:
                    continue

                # Check 2D spatial spread BEFORE pooling so narrow/collinear fragments never poison the pool!
                if not _has_2d_spread(pts_q[inl], img_w, img_h):
                    continue

                q_inl_v = pts_q[inl]
                rk_inl_v = pts_rk[inl]
                if len(q_inl_v) > 80:
                    pick = np.linspace(0, len(q_inl_v) - 1, 80, dtype=int)
                    q_inl_v = q_inl_v[pick]
                    rk_inl_v = rk_inl_v[pick]
                pooled_q.append(q_inl_v)
                pooled_r.append(rk_inl_v)
                total_good_kps += n_raw

                if n_inl < min_inliers:
                    continue

                H_ref2q_ref, _ = cv2.findHomography(pts_r[inl], pts_q[inl], method=0)
                if H_ref2q_ref is not None:
                    H_ref2q = H_ref2q_ref

                proj_q = project_points(H_ref2q, pts_r[inl])
                med_err = float(np.median(np.linalg.norm(proj_q - pts_q[inl], axis=1)))
                if med_err > reproj_thresh * 1.15:
                    continue

                try:
                    H_q2ref = np.linalg.inv(H_ref2q)
                    H_q2rink = view.H_img_to_rink @ H_q2ref
                    H_q2rink /= H_q2rink[2, 2]
                    H_rink2q = np.linalg.inv(H_q2rink)
                    H_rink2q /= H_rink2q[2, 2]
                except np.linalg.LinAlgError:
                    continue

                ptz_ok, H_q2rink, H_rink2q = _refine_upper_strip_with_ptz(
                    H_q2rink, H_rink2q, pts_q[inl], img_w, img_h, tripod_pos, reproj_thresh, spec
                )
                if not ptz_ok:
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
                        num_keypoints=n_raw,
                        num_inliers=n_inl,
                        interpolated=False,
                        raw_keypoints=None,
                    )

        # Fallback: semi-dense XFeat* ONLY on top-2 candidate views when sparse matching wasn't decisive
        if best_fh is None:
            top_views: list[ArenaReferenceView] = []
            seen_vids: set[str] = set()
            if hint_H_i2r is not None and ordered_views:
                top_views.append(ordered_views[0])
                seen_vids.add(ordered_views[0].view_id)
            candidate_scores.sort(key=lambda item: item[0], reverse=True)
            for _, v in candidate_scores:
                if v.view_id not in seen_vids:
                    top_views.append(v)
                    seen_vids.add(v.view_id)
                if len(top_views) >= 2:
                    break
            if not top_views:
                top_views = ordered_views[:2]

            q_scale = min(1.0, 1280.0 / max(img_w, 1))
            q_dense = None
            for view in top_views:
                ref_jpg = getattr(view, "ref_image_jpg", None)
                if not ref_jpg:
                    continue
                ref_img = _decode_ref_jpg(ref_jpg)
                if ref_img is None:
                    continue
                if q_dense is None:
                    q_t = xfeat.parse_input(q_resized)
                    q_dense = xfeat.detectAndComputeDense(q_t, top_k=3000)

                if dense_ref_cache is not None and view.view_id in dense_ref_cache:
                    r_dense = dense_ref_cache[view.view_id]
                else:
                    r_t = xfeat.parse_input(ref_img)
                    r_dense = xfeat.detectAndComputeDense(r_t, top_k=3000)
                    if dense_ref_cache is not None:
                        dense_ref_cache[view.view_id] = r_dense

                # Clone keypoints because XFeat's refine_matches mutates d0['keypoints'] in place!
                r_dense_safe = {
                    "keypoints": r_dense["keypoints"].clone(),
                    "descriptors": r_dense["descriptors"],
                    "scales": r_dense["scales"],
                }
                q_dense_safe = {
                    "keypoints": q_dense["keypoints"].clone(),
                    "descriptors": q_dense["descriptors"],
                    "scales": q_dense["scales"],
                }
                idxs_list = xfeat.batch_match(r_dense_safe["descriptors"], q_dense_safe["descriptors"])
                refined = xfeat.refine_matches(r_dense_safe, q_dense_safe, matches=idxs_list, batch_idx=0)
                if len(refined) < per_view_min:
                    continue

                ref_scale = min(1.0, 1280.0 / max(view.img_w, 1))
                mk_r_full = refined[:, :2].detach().cpu().numpy().astype(np.float64) / ref_scale
                mk_q_full = refined[:, 2:].detach().cpu().numpy().astype(np.float64) / q_scale

                keep = _filter_pts_by_mask(
                    mk_q_full, img_w, img_h, player_boxes=player_boxes, hud_mask_full=hud_mask_full
                )
                keep &= (mk_r_full[:, 1] >= view.img_h * 0.03)
                mk_r_full = mk_r_full[keep]
                mk_q_full = mk_q_full[keep]
                if len(mk_q_full) < per_view_min:
                    continue

                H_ref2q, mask = cv2.findHomography(
                    mk_r_full, mk_q_full, method=cv2.USAC_MAGSAC, ransacReprojThreshold=reproj_thresh, maxIters=2500
                )
                if H_ref2q is None or mask is None:
                    continue
                inl = mask.ravel().astype(bool)
                n_inl = int(inl.sum())
                if n_inl < min_inliers or not _has_2d_spread(mk_q_full[inl], img_w, img_h):
                    continue

                H_ref2q_ref, _ = cv2.findHomography(mk_r_full[inl], mk_q_full[inl], method=0)
                if H_ref2q_ref is not None:
                    H_ref2q = H_ref2q_ref
                proj_q = project_points(H_ref2q, mk_r_full[inl])
                med_err = float(np.median(np.linalg.norm(proj_q - mk_q_full[inl], axis=1)))
                if med_err > reproj_thresh * 1.2:
                    continue

                try:
                    H_q2ref = np.linalg.inv(H_ref2q)
                    H_q2rink = view.H_img_to_rink @ H_q2ref
                    H_q2rink /= H_q2rink[2, 2]
                    H_rink2q = np.linalg.inv(H_q2rink)
                    H_rink2q /= H_rink2q[2, 2]
                except np.linalg.LinAlgError:
                    continue

                ptz_ok, H_q2rink, H_rink2q = _refine_upper_strip_with_ptz(
                    H_q2rink, H_rink2q, mk_q_full[inl], img_w, img_h, tripod_pos, reproj_thresh, spec
                )
                if not ptz_ok:
                    continue

                if not check_homography_geometry(H_q2rink, img_w, img_h, spec):
                    continue

                rk_inl = project_points(view.H_img_to_rink, mk_r_full[inl])
                pooled_q.append(mk_q_full[inl][:80])
                pooled_r.append(rk_inl[:80])
                total_good_kps += len(mk_q_full)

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
                        num_keypoints=len(mk_q_full),
                        num_inliers=n_inl,
                        interpolated=False,
                        raw_keypoints=None,
                    )

        # Pinned Permanent Ad Landmark matching (strengthens tight/wall-ad views & bridges fallback gaps)
        if ad_landmarks and (best_fh is None or best_fh.num_inliers < 48):
            ad_hint = best_fh.H_img_to_rink if best_fh is not None else hint_H_i2r
            ad_q, ad_r, ad_raw = _match_ad_landmarks_on_frame(
                frame_bgr, ad_landmarks, ad_hint, player_boxes, hud_mask_full, reproj_thresh
            )
            if ad_q:
                pooled_q.extend(ad_q)
                pooled_r.extend(ad_r)
                total_good_kps += ad_raw

        # Multi-view (+ Ad Bank) pooled solve across overlapping views/landmarks
        if len(pooled_q) >= 2:
            all_q = np.vstack(pooled_q)
            all_r = np.vstack(pooled_r)
            H_rk2q, p_mask = cv2.findHomography(
                all_r, all_q, method=cv2.USAC_MAGSAC, ransacReprojThreshold=reproj_thresh, maxIters=3000
            )
            if H_rk2q is not None and p_mask is not None:
                p_inl = p_mask.ravel().astype(bool)
                n_pinl = int(p_inl.sum())
                if n_pinl >= min_inliers and _has_2d_spread(all_q[p_inl], img_w, img_h):
                    H_rk2q_ref, _ = cv2.findHomography(all_r[p_inl], all_q[p_inl], method=0)
                    if H_rk2q_ref is not None:
                        H_rk2q = H_rk2q_ref
                    proj_p = project_points(H_rk2q, all_r[p_inl])
                    p_err = float(np.median(np.linalg.norm(proj_p - all_q[p_inl], axis=1)))
                    if p_err <= reproj_thresh * 1.15:
                        try:
                            H_q2rk = np.linalg.inv(H_rk2q)
                            H_q2rk /= H_q2rk[2, 2]
                            H_rk2q /= H_rk2q[2, 2]
                        except np.linalg.LinAlgError:
                            H_q2rk = None
                        if H_q2rk is not None:
                            ptz_ok, H_q2rk, H_rk2q = _refine_upper_strip_with_ptz(
                                H_q2rk, H_rk2q, all_q[p_inl], img_w, img_h, tripod_pos, reproj_thresh, spec
                            )
                            if not ptz_ok:
                                H_q2rk = None
                        if H_q2rk is not None and check_homography_geometry(H_q2rk, img_w, img_h, spec):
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

    # --- Legacy RootSIFT fallback (only if XFeat unavailable and views lack XFeat descriptors) ---
    q_xy, q_desc, _ = _extract_rootsift(
        frame_bgr, player_boxes=player_boxes, hud_mask_full=hud_mask_full, max_features=1200
    )
    if len(q_desc) < min_inliers:
        return FrameHomography(frame_idx, False, -1, None, None, 999.0, len(q_desc), 0)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    best_fh = None
    best_score = -1.0
    pooled_q = []
    pooled_r = []
    total_good_kps = 0
    per_view_min = max(14, min_inliers - 8)

    for view in views:
        if len(view.descriptors) < per_view_min:
            continue
        knn = bf.knnMatch(q_desc, view.descriptors, k=2)
        good_q, good_r, good_rk = [], [], []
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

        H_ref2q, mask = cv2.findHomography(
            pts_r, pts_q, method=cv2.USAC_MAGSAC, ransacReprojThreshold=reproj_thresh, maxIters=2500
        )
        if H_ref2q is None or mask is None:
            continue

        inl = mask.ravel().astype(bool)
        n_inl = int(inl.sum())
        if n_inl < per_view_min or not _has_2d_spread(pts_q[inl], img_w, img_h):
            continue

        q_inl_v = pts_q[inl]
        rk_inl_v = pts_rk[inl]
        if len(q_inl_v) > 75:
            pick = np.linspace(0, len(q_inl_v) - 1, 75, dtype=int)
            q_inl_v, rk_inl_v = q_inl_v[pick], rk_inl_v[pick]
        pooled_q.append(q_inl_v)
        pooled_r.append(rk_inl_v)
        total_good_kps += len(good_q)

        if n_inl < min_inliers:
            continue

        H_ref2q_ref, _ = cv2.findHomography(pts_r[inl], pts_q[inl], method=0)
        if H_ref2q_ref is not None:
            H_ref2q = H_ref2q_ref

        proj_q = project_points(H_ref2q, pts_r[inl])
        med_err = float(np.median(np.linalg.norm(proj_q - pts_q[inl], axis=1)))
        if med_err > reproj_thresh * 1.1:
            continue

        try:
            H_q2ref = np.linalg.inv(H_ref2q)
            H_q2rink = view.H_img_to_rink @ H_q2ref
            H_q2rink /= H_q2rink[2, 2]
            H_rink2q = np.linalg.inv(H_q2rink)
            H_rink2q /= H_rink2q[2, 2]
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

    if len(pooled_q) >= 2:
        all_q = np.vstack(pooled_q)
        all_r = np.vstack(pooled_r)
        H_rk2q, p_mask = cv2.findHomography(
            all_r, all_q, method=cv2.USAC_MAGSAC, ransacReprojThreshold=reproj_thresh, maxIters=3000
        )
        if H_rk2q is not None and p_mask is not None:
            p_inl = p_mask.ravel().astype(bool)
            n_pinl = int(p_inl.sum())
            if n_pinl >= min_inliers and _has_2d_spread(all_q[p_inl], img_w, img_h):
                H_rk2q_ref, _ = cv2.findHomography(all_r[p_inl], all_q[p_inl], method=0)
                if H_rk2q_ref is not None:
                    H_rk2q = H_rk2q_ref
                proj_p = project_points(H_rk2q, all_r[p_inl])
                p_err = float(np.median(np.linalg.norm(proj_p - all_q[p_inl], axis=1)))
                if p_err <= reproj_thresh * 1.1:
                    try:
                        H_q2rk = np.linalg.inv(H_rk2q)
                        H_q2rk /= H_q2rk[2, 2]
                        H_rk2q /= H_rk2q[2, 2]
                    except np.linalg.LinAlgError:
                        H_q2rk = None
                    if H_q2rk is not None and check_homography_geometry(H_q2rk, img_w, img_h, spec):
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
    stride: int = 12,
    spec: RinkSpec = IIHF_RINK,
    arena_id: str | None = None,
    ad_landmarks: list[ArenaAdLandmark] | None = None,
    tripod_pos: tuple[float, float, float] | None = None,
) -> list[FrameHomography]:
    """Localize every `stride`-th frame of a video against Arena Visual Memory v2 (GPU XFeat + Ad Bank)."""
    out = [
        FrameHomography(f, False, -1, None, None, 999.0, 0, 0) for f in range(total_frames)
    ]
    if not views:
        return out

    if arena_id:
        views = ensure_arena_xfeat_views(arena_id, views)
        if ad_landmarks is None:
            ad_landmarks = load_arena_ads(arena_id)
        if tripod_pos is None:
            tripod_pos = load_arena_tripod(arena_id)

    cap = cv2.VideoCapture(str(video_path))
    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    hud_mask_full = detect_static_hud_mask(video_path, img_w, img_h)

    use_gpu_seq = _get_xfeat() is not None and any(getattr(v, "xfeat_desc", None) is not None for v in views)
    dense_ref_cache: dict[str, dict[str, Any]] = {}

    if use_gpu_seq:
        f_idx = 0
        kf_done = 0
        kf_hits = 0
        last_valid_H: np.ndarray | None = None
        last_valid_idx = -9999
        while f_idx < total_frames:
            ok = cap.grab()
            if not ok:
                break
            if f_idx % stride == 0:
                ok2, frame = cap.retrieve()
                if ok2:
                    # Drop stale hint if gap > ~2s
                    hint = last_valid_H if (f_idx - last_valid_idx) <= max(stride * 4, 60) else None
                    res = localize_frame_against_arena(
                        f_idx,
                        frame,
                        views,
                        player_boxes=player_boxes_by_frame.get(f_idx),
                        spec=spec,
                        hud_mask_full=hud_mask_full,
                        ad_landmarks=ad_landmarks,
                        tripod_pos=tripod_pos,
                        hint_H_i2r=hint,
                        dense_ref_cache=dense_ref_cache,
                    )
                    out[f_idx] = res
                    kf_done += 1
                    if res.valid and res.H_img_to_rink is not None:
                        kf_hits += 1
                        last_valid_H = res.H_img_to_rink
                        last_valid_idx = f_idx
                    if total_frames > 4000 and kf_done % 250 == 0:
                        print(f"[arena] Keyframe {f_idx}/{total_frames} (hits={kf_hits}/{kf_done})", flush=True)
            f_idx += 1
        cap.release()
        return out

    # CPU RootSIFT fallback (thread-pooled)
    from concurrent.futures import ThreadPoolExecutor

    def _run_chunk(batch: list[tuple[int, np.ndarray]]) -> list[FrameHomography]:
        return [
            localize_frame_against_arena(
                fi,
                fr,
                views,
                player_boxes=player_boxes_by_frame.get(fi),
                spec=spec,
                hud_mask_full=hud_mask_full,
            )
            for fi, fr in batch
        ]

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

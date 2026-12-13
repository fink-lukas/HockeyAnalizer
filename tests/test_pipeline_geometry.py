"""Sanity checks for IIHF rink geometry, 56-keypoint symmetry, and homography smoothing."""

import numpy as np

from pipeline.homography import (
    FrameHomography,
    estimate_frame_homography,
    project_points,
    smooth_homographies_offline,
)
from pipeline.rink_template import (
    HOCKEYRINK_KEYPOINTS_IIHF,
    IIHF_RINK,
    KEYPOINT_COORDS_ARRAY,
    clamp_to_rink,
    is_inside_rink,
)


def test_56_keypoints_exist_and_within_rink():
    assert len(HOCKEYRINK_KEYPOINTS_IIHF) == 56
    assert KEYPOINT_COORDS_ARRAY.shape == (56, 2)
    for idx, (x, y) in HOCKEYRINK_KEYPOINTS_IIHF.items():
        assert 0.0 <= x <= IIHF_RINK.length_m, f"kp {idx} x={x} out of bounds"
        assert 0.0 <= y <= IIHF_RINK.width_m, f"kp {idx} y={y} out of bounds"


def test_rounded_corner_filtering():
    # Center ice is inside
    assert is_inside_rink(30.0, 15.0, margin=0.0)
    # Sharp corner (0.2, 0.2) is outside the 8.5m rounded boards
    assert not is_inside_rink(0.2, 0.2, margin=0.0)
    # Clamping pulls it back inside
    cx, cy = clamp_to_rink(0.2, 0.2)
    assert is_inside_rink(cx, cy, margin=0.05)


def test_synthetic_homography_roundtrip_and_smoothing():
    # Create a known synthetic projective camera looking at center ice
    src_rink = np.array([[10.0, 0.0], [50.0, 0.0], [50.0, 30.0], [10.0, 30.0]], dtype=np.float32)
    dst_img = np.array([[280.0, 260.0], [1640.0, 260.0], [1860.0, 980.0], [60.0, 980.0]], dtype=np.float32)
    import cv2

    H_true_r2i = cv2.getPerspectiveTransform(src_rink, dst_img).astype(np.float64)
    proj_kps = project_points(H_true_r2i, KEYPOINT_COORDS_ARRAY)

    rng = np.random.default_rng(7)
    raw_homs: list[FrameHomography] = []
    for f in range(25):
        if f in (11, 12):  # simulate 2 occluded frames
            raw_homs.append(estimate_frame_homography(f, None, 1920, 1080))
            continue
        kps = np.zeros((56, 3), dtype=np.float64)
        for i in range(56):
            x, y = proj_kps[i]
            if 5 <= x <= 1915 and 5 <= y <= 1075:
                kps[i] = [x + rng.normal(0, 1.5), y + rng.normal(0, 1.5), 0.95]
        raw_homs.append(estimate_frame_homography(f, kps, 1920, 1080))

    smoothed = smooth_homographies_offline(raw_homs, set(), 1920, 1080)
    assert all(fh.valid for fh in smoothed), "All frames including 2-frame gap should be valid"
    assert smoothed[11].interpolated and smoothed[12].interpolated

    # Check projected center ice accuracy (< 0.15m)
    center_px = project_points(H_true_r2i, np.array([30.0, 15.0]))
    recovered = project_points(smoothed[12].H_img_to_rink, center_px)
    err = float(np.linalg.norm(recovered - np.array([30.0, 15.0])))
    assert err < 0.15, f"Center ice error too high: {err:.3f}m"


if __name__ == "__main__":
    test_56_keypoints_exist_and_within_rink()
    test_rounded_corner_filtering()
    test_synthetic_homography_roundtrip_and_smoothing()
    print("ALL GEOMETRY TESTS PASSED")

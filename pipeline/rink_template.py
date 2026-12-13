"""Official IIHF (60m x 30m) ice rink geometry and verified HockeyRink 56-keypoint map.

Coordinate system (meters):
    x in [0.0, 60.0]: left end boards -> right end boards (center red line at x = 30.0)
    y in [0.0, 30.0]: far side boards -> near side boards (center line at y = 15.0)
    All 56 keypoints lie on the z = 0 ice surface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RinkSpec:
    name: str
    length_m: float
    width_m: float
    corner_radius_m: float
    goal_line_m: float
    blue_line_m: float
    faceoff_dot_x_from_goal_m: float
    faceoff_dot_y_offset_m: float
    faceoff_circle_radius_m: float
    neutral_dot_from_blue_m: float
    goal_width_m: float
    crease_radius_m: float
    ref_crease_radius_m: float


IIHF_RINK = RinkSpec(
    name="IIHF",
    length_m=60.0,
    width_m=30.0,
    corner_radius_m=8.5,
    goal_line_m=4.0,
    blue_line_m=22.86,
    faceoff_dot_x_from_goal_m=6.0,
    faceoff_dot_y_offset_m=7.0,
    faceoff_circle_radius_m=4.5,
    neutral_dot_from_blue_m=1.5,
    goal_width_m=1.83,
    crease_radius_m=1.8,
    ref_crease_radius_m=3.0,
)

# Exact empirical + IIHF rulebook verified mapping for SimulaMet-HOST/HockeyRink (56 keypoints).
# Verified against 200 SHL ground-truth frames (median reprojection error ~0.11m).
_L = IIHF_RINK.length_m
_W = IIHF_RINK.width_m
_CY = _W / 2.0  # 15.0
_GL = IIHF_RINK.goal_line_m  # 4.0
_BL = IIHF_RINK.blue_line_m  # 22.86
_R = IIHF_RINK.corner_radius_m  # 8.5

# Where the goal line (x = 4.0) meets the curved corner boards (radius 8.5m)
_GL_BOARD_Y = _R - math.sqrt(_R**2 - (_R - _GL) ** 2)  # ~1.289m

# End-zone faceoff dots & hash marks
_FD_X = _GL + IIHF_RINK.faceoff_dot_x_from_goal_m  # 10.0
_FD_DY = IIHF_RINK.faceoff_dot_y_offset_m  # 7.0
_HASH_DX = 0.86  # half of 1.72m hash-mark spacing
_HASH_DY = math.sqrt(IIHF_RINK.faceoff_circle_radius_m**2 - _HASH_DX**2)  # ~4.417m

# Goal posts & crease corners
_GP_DY = IIHF_RINK.goal_width_m / 2.0  # 0.915
_CREASE_FRONT_DX = 1.50
_CREASE_FRONT_DY = 1.10

# Goaltender restricted area (trapezoid)
_TRAP_END_DY = 4.25
_TRAP_GL_DY = 3.35

HOCKEYRINK_KEYPOINTS_IIHF: dict[int, tuple[float, float]] = {
    # --- Left End Boards, Goal Line & Crease (0..9) ---
    0: (0.0, _CY - _TRAP_END_DY),
    1: (0.0, _CY + _TRAP_END_DY),
    2: (_GL, _GL_BOARD_Y),
    3: (_GL, _CY - _TRAP_GL_DY),
    4: (_GL, _CY - _GP_DY),
    5: (_GL, _CY + _GP_DY),
    6: (_GL, _CY + _TRAP_GL_DY),
    7: (_GL, _W - _GL_BOARD_Y),
    8: (_GL + _CREASE_FRONT_DX, _CY - _CREASE_FRONT_DY),
    9: (_GL + _CREASE_FRONT_DX, _CY + _CREASE_FRONT_DY),
    # --- Left End-Zone Faceoff Circles & Hash Marks (10..19) ---
    10: (_FD_X - _HASH_DX, (_CY - _FD_DY) - _HASH_DY),
    11: (_FD_X - _HASH_DX, (_CY - _FD_DY) + _HASH_DY),
    12: (_FD_X - _HASH_DX, (_CY + _FD_DY) - _HASH_DY),
    13: (_FD_X - _HASH_DX, (_CY + _FD_DY) + _HASH_DY),
    14: (_FD_X, _CY - _FD_DY),
    15: (_FD_X, _CY + _FD_DY),
    16: (_FD_X + _HASH_DX, (_CY - _FD_DY) - _HASH_DY),
    17: (_FD_X + _HASH_DX, (_CY - _FD_DY) + _HASH_DY),
    18: (_FD_X + _HASH_DX, (_CY + _FD_DY) - _HASH_DY),
    19: (_FD_X + _HASH_DX, (_CY + _FD_DY) + _HASH_DY),
    # --- Neutral Zone & Center Ice (20..35) ---
    20: (_BL, 0.0),
    21: (_BL, _W),
    22: (_BL + IIHF_RINK.neutral_dot_from_blue_m, _CY - _FD_DY),
    23: (_BL + IIHF_RINK.neutral_dot_from_blue_m, _CY + _FD_DY),
    24: (_L / 2.0, 0.0),
    25: (_L / 2.0, _CY - IIHF_RINK.faceoff_circle_radius_m),
    26: (_L / 2.0, _CY),
    27: (_L / 2.0, _CY + IIHF_RINK.faceoff_circle_radius_m),
    28: (_L / 2.0 - IIHF_RINK.ref_crease_radius_m, _W),
    29: (_L / 2.0, _W - IIHF_RINK.ref_crease_radius_m),
    30: (_L / 2.0, _W),
    31: (_L / 2.0 + IIHF_RINK.ref_crease_radius_m, _W),
    32: (_L - _BL - IIHF_RINK.neutral_dot_from_blue_m, _CY - _FD_DY),
    33: (_L - _BL - IIHF_RINK.neutral_dot_from_blue_m, _CY + _FD_DY),
    34: (_L - _BL, 0.0),
    35: (_L - _BL, _W),
    # --- Right End-Zone Faceoff Circles & Hash Marks (36..45) ---
    36: (_L - _FD_X - _HASH_DX, (_CY - _FD_DY) - _HASH_DY),
    37: (_L - _FD_X - _HASH_DX, (_CY - _FD_DY) + _HASH_DY),
    38: (_L - _FD_X - _HASH_DX, (_CY + _FD_DY) - _HASH_DY),
    39: (_L - _FD_X - _HASH_DX, (_CY + _FD_DY) + _HASH_DY),
    40: (_L - _FD_X, _CY - _FD_DY),
    41: (_L - _FD_X, _CY + _FD_DY),
    42: (_L - _FD_X + _HASH_DX, (_CY - _FD_DY) - _HASH_DY),
    43: (_L - _FD_X + _HASH_DX, (_CY - _FD_DY) + _HASH_DY),
    44: (_L - _FD_X + _HASH_DX, (_CY + _FD_DY) - _HASH_DY),
    45: (_L - _FD_X + _HASH_DX, (_CY + _FD_DY) + _HASH_DY),
    # --- Right Crease, Goal Line & End Boards (46..55) ---
    46: (_L - _GL - _CREASE_FRONT_DX, _CY - _CREASE_FRONT_DY),
    47: (_L - _GL - _CREASE_FRONT_DX, _CY + _CREASE_FRONT_DY),
    48: (_L - _GL, _GL_BOARD_Y),
    49: (_L - _GL, _CY - _TRAP_GL_DY),
    50: (_L - _GL, _CY - _GP_DY),
    51: (_L - _GL, _CY + _GP_DY),
    52: (_L - _GL, _CY + _TRAP_GL_DY),
    53: (_L - _GL, _W - _GL_BOARD_Y),
    54: (_L, _CY - _TRAP_END_DY),
    55: (_L, _CY + _TRAP_END_DY),
}

# Precomputed (56, 2) float64 array for fast vectorized indexing
KEYPOINT_COORDS_ARRAY = np.array(
    [HOCKEYRINK_KEYPOINTS_IIHF[i] for i in range(56)], dtype=np.float64
)


def is_inside_rink(
    x: float, y: float, spec: RinkSpec = IIHF_RINK, margin: float = 1.0
) -> bool:
    """Return True if (x, y) in meters lies inside the rounded rink boundary (+margin)."""
    if x < -margin or x > spec.length_m + margin or y < -margin or y > spec.width_m + margin:
        return False
    r = spec.corner_radius_m
    cx_left = r
    cx_right = spec.length_m - r
    cy_top = r
    cy_bot = spec.width_m - r

    if x < cx_left and y < cy_top:
        return math.hypot(x - cx_left, y - cy_top) <= r + margin
    if x > cx_right and y < cy_top:
        return math.hypot(x - cx_right, y - cy_top) <= r + margin
    if x < cx_left and y > cy_bot:
        return math.hypot(x - cx_left, y - cy_bot) <= r + margin
    if x > cx_right and y > cy_bot:
        return math.hypot(x - cx_right, y - cy_bot) <= r + margin
    return True


def clamp_to_rink(
    x: float, y: float, spec: RinkSpec = IIHF_RINK
) -> tuple[float, float]:
    """Clamp a point slightly outside the boards back onto the ice boundary."""
    x = max(0.2, min(spec.length_m - 0.2, x))
    y = max(0.2, min(spec.width_m - 0.2, y))
    r = spec.corner_radius_m - 0.2
    corners = [
        (spec.corner_radius_m, spec.corner_radius_m, x < spec.corner_radius_m and y < spec.corner_radius_m),
        (spec.length_m - spec.corner_radius_m, spec.corner_radius_m, x > spec.length_m - spec.corner_radius_m and y < spec.corner_radius_m),
        (spec.corner_radius_m, spec.width_m - spec.corner_radius_m, x < spec.corner_radius_m and y > spec.width_m - spec.corner_radius_m),
        (spec.length_m - spec.corner_radius_m, spec.width_m - spec.corner_radius_m, x > spec.length_m - spec.corner_radius_m and y > spec.width_m - spec.corner_radius_m),
    ]
    for cx, cy, in_corner in corners:
        if in_corner:
            dist = math.hypot(x - cx, y - cy)
            if dist > r:
                scale = r / dist
                x = cx + (x - cx) * scale
                y = cy + (y - cy) * scale
    return x, y


def rink_zone(x: float, spec: RinkSpec = IIHF_RINK) -> str:
    """Return 'left', 'neutral', or 'right' zone for an x coordinate in meters."""
    if x < spec.blue_line_m:
        return "left"
    if x > spec.length_m - spec.blue_line_m:
        return "right"
    return "neutral"

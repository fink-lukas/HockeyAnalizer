/** All 56 official IIHF (60m x 30m) snap landmarks for fast, multi-point keyframe calibration. */

export interface IIHFLandmark {
  id: string;
  label: string;
  x: number;
  y: number;
}

const HASH_DY = Math.sqrt(4.5 * 4.5 - 0.86 * 0.86); // 4.417m

export const IIHF_SNAP_LANDMARKS: IIHFLandmark[] = [
  // Center ice & referee crease
  { id: "center_dot", label: "Center Ice Dot", x: 30.0, y: 15.0 },
  { id: "red_far", label: "Red Line × Far Boards", x: 30.0, y: 0.0 },
  { id: "red_near", label: "Red Line × Near Boards", x: 30.0, y: 30.0 },
  { id: "center_top", label: "Center Circle Far", x: 30.0, y: 10.5 },
  { id: "center_bot", label: "Center Circle Near", x: 30.0, y: 19.5 },
  { id: "center_left", label: "Center Circle Left", x: 25.5, y: 15.0 },
  { id: "center_right", label: "Center Circle Right", x: 34.5, y: 15.0 },
  { id: "ref_left", label: "Ref Crease Left × Near Boards", x: 27.0, y: 30.0 },
  { id: "ref_top", label: "Ref Crease Apex", x: 30.0, y: 27.0 },
  { id: "ref_right", label: "Ref Crease Right × Near Boards", x: 33.0, y: 30.0 },

  // Blue lines
  { id: "lblue_far", label: "Left Blue × Far Boards", x: 22.86, y: 0.0 },
  { id: "lblue_near", label: "Left Blue × Near Boards", x: 22.86, y: 30.0 },
  { id: "rblue_far", label: "Right Blue × Far Boards", x: 37.14, y: 0.0 },
  { id: "rblue_near", label: "Right Blue × Near Boards", x: 37.14, y: 30.0 },

  // Neutral zone faceoff dots
  { id: "lnz_far", label: "Left Neutral Dot (Far)", x: 24.36, y: 8.0 },
  { id: "lnz_near", label: "Left Neutral Dot (Near)", x: 24.36, y: 22.0 },
  { id: "rnz_far", label: "Right Neutral Dot (Far)", x: 35.64, y: 8.0 },
  { id: "rnz_near", label: "Right Neutral Dot (Near)", x: 35.64, y: 22.0 },

  // Left end zone: goal line, trapezoid, crease, faceoff circles + hash marks
  { id: "l_trap_end_far", label: "Left Trapezoid × End Boards (Far)", x: 0.0, y: 10.75 },
  { id: "l_trap_end_near", label: "Left Trapezoid × End Boards (Near)", x: 0.0, y: 19.25 },
  { id: "l_gl_far", label: "Left Goal Line × Far Boards", x: 4.0, y: 1.29 },
  { id: "l_gl_trap_far", label: "Left Goal Line × Trapezoid (Far)", x: 4.0, y: 11.65 },
  { id: "l_post_far", label: "Left Goal Post (Far)", x: 4.0, y: 14.085 },
  { id: "l_post_near", label: "Left Goal Post (Near)", x: 4.0, y: 15.915 },
  { id: "l_gl_trap_near", label: "Left Goal Line × Trapezoid (Near)", x: 4.0, y: 18.35 },
  { id: "l_gl_near", label: "Left Goal Line × Near Boards", x: 4.0, y: 28.71 },
  { id: "l_crease_far", label: "Left Crease Front (Far)", x: 5.5, y: 13.9 },
  { id: "l_crease_near", label: "Left Crease Front (Near)", x: 5.5, y: 16.1 },
  { id: "l_dot_far", label: "Left Faceoff Dot (Far)", x: 10.0, y: 8.0 },
  { id: "l_dot_near", label: "Left Faceoff Dot (Near)", x: 10.0, y: 22.0 },
  { id: "l_hf_tl", label: "Left Far Circle Hash (Top-L)", x: 9.14, y: 8.0 - HASH_DY },
  { id: "l_hf_tr", label: "Left Far Circle Hash (Top-R)", x: 10.86, y: 8.0 - HASH_DY },
  { id: "l_hf_bl", label: "Left Far Circle Hash (Bot-L)", x: 9.14, y: 8.0 + HASH_DY },
  { id: "l_hf_br", label: "Left Far Circle Hash (Bot-R)", x: 10.86, y: 8.0 + HASH_DY },
  { id: "l_hn_tl", label: "Left Near Circle Hash (Top-L)", x: 9.14, y: 22.0 - HASH_DY },
  { id: "l_hn_tr", label: "Left Near Circle Hash (Top-R)", x: 10.86, y: 22.0 - HASH_DY },
  { id: "l_hn_bl", label: "Left Near Circle Hash (Bot-L)", x: 9.14, y: 22.0 + HASH_DY },
  { id: "l_hn_br", label: "Left Near Circle Hash (Bot-R)", x: 10.86, y: 22.0 + HASH_DY },

  // Right end zone: goal line, trapezoid, crease, faceoff circles + hash marks
  { id: "r_trap_end_far", label: "Right Trapezoid × End Boards (Far)", x: 60.0, y: 10.75 },
  { id: "r_trap_end_near", label: "Right Trapezoid × End Boards (Near)", x: 60.0, y: 19.25 },
  { id: "r_gl_far", label: "Right Goal Line × Far Boards", x: 56.0, y: 1.29 },
  { id: "r_gl_trap_far", label: "Right Goal Line × Trapezoid (Far)", x: 56.0, y: 11.65 },
  { id: "r_post_far", label: "Right Goal Post (Far)", x: 56.0, y: 14.085 },
  { id: "r_post_near", label: "Right Goal Post (Near)", x: 56.0, y: 15.915 },
  { id: "r_gl_trap_near", label: "Right Goal Line × Trapezoid (Near)", x: 56.0, y: 18.35 },
  { id: "r_gl_near", label: "Right Goal Line × Near Boards", x: 56.0, y: 28.71 },
  { id: "r_crease_far", label: "Right Crease Front (Far)", x: 54.5, y: 13.9 },
  { id: "r_crease_near", label: "Right Crease Front (Near)", x: 54.5, y: 16.1 },
  { id: "r_dot_far", label: "Right Faceoff Dot (Far)", x: 50.0, y: 8.0 },
  { id: "r_dot_near", label: "Right Faceoff Dot (Near)", x: 50.0, y: 22.0 },
  { id: "r_hf_tl", label: "Right Far Circle Hash (Top-L)", x: 49.14, y: 8.0 - HASH_DY },
  { id: "r_hf_tr", label: "Right Far Circle Hash (Top-R)", x: 50.86, y: 8.0 - HASH_DY },
  { id: "r_hf_bl", label: "Right Far Circle Hash (Bot-L)", x: 49.14, y: 8.0 + HASH_DY },
  { id: "r_hf_br", label: "Right Far Circle Hash (Bot-R)", x: 50.86, y: 8.0 + HASH_DY },
  { id: "r_hn_tl", label: "Right Near Circle Hash (Top-L)", x: 49.14, y: 22.0 - HASH_DY },
  { id: "r_hn_tr", label: "Right Near Circle Hash (Top-R)", x: 50.86, y: 22.0 - HASH_DY },
  { id: "r_hn_bl", label: "Right Near Circle Hash (Bot-L)", x: 49.14, y: 22.0 + HASH_DY },
  { id: "r_hn_br", label: "Right Near Circle Hash (Bot-R)", x: 50.86, y: 22.0 + HASH_DY },
];

export function snapToLandmark(
  x: number,
  y: number,
  snapRadiusM = 1.65
): { x: number; y: number; label: string; snapped: boolean } {
  let best: IIHFLandmark | null = null;
  let bestDist = snapRadiusM;
  for (const lm of IIHF_SNAP_LANDMARKS) {
    const d = Math.hypot(lm.x - x, lm.y - y);
    if (d < bestDist) {
      bestDist = d;
      best = lm;
    }
  }
  if (best) {
    return { x: best.x, y: best.y, label: best.label, snapped: true };
  }
  return {
    x: Math.round(x * 100) / 100,
    y: Math.round(y * 100) / 100,
    label: `Custom (${x.toFixed(1)}m, ${y.toFixed(1)}m)`,
    snapped: false,
  };
}

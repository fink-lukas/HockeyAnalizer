import React, { useEffect, useRef, useState } from "react";
import { computeVisibleIcePolygon } from "../homographyMath";
import { IIHF_SNAP_LANDMARKS, snapToLandmark } from "../landmarks";
import {
  AnchorPoint,
  ClipOverrides,
  DrawTool,
  FrameData,
  PlayerFrame,
  RinkMeta,
  TeamKey,
  TelestrationShape,
} from "../types";

interface RinkCanvasProps {
  rink: RinkMeta;
  videoWidth: number;
  videoHeight: number;
  frames: FrameData[];
  currentFrameIdx: number;
  fps: number;
  teamColors: Record<TeamKey, string>;
  overrides: ClipOverrides;
  selectedTrackId: number | null;
  onSelectTrack: (trackId: number | null) => void;
  showTrails: boolean;
  showSpeeds: boolean;
  showHeatmap: boolean;
  showRefs: boolean;
  showPuck: boolean;
  showCameraFov: boolean;
  highlightedTrackIds?: Set<number> | null;
  overrideH?: number[] | null;
  drawTool: DrawTool;
  drawColor: string;
  shapes: TelestrationShape[];
  onAddShape: (shape: TelestrationShape) => void;
  calibrating?: boolean;
  awaitingRinkClick?: boolean;
  activeLineId?: string | null;
  draftPoints?: AnchorPoint[];
  onClickRinkLandmark?: (rinkX: number, rinkY: number, label: string) => void;
  onMovePointRink?: (index: number, rinkX: number, rinkY: number, label: string) => void;
}

const PAD = 22;

function hexLuminance(hex: string): number {
  const h = hex.replace("#", "");
  if (h.length !== 6) return 128;
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

function drawRoundedRinkPath(
  ctx: CanvasRenderingContext2D,
  x0: number,
  y0: number,
  w: number,
  h: number,
  r: number
) {
  ctx.beginPath();
  ctx.moveTo(x0 + r, y0);
  ctx.lineTo(x0 + w - r, y0);
  ctx.arcTo(x0 + w, y0, x0 + w, y0 + r, r);
  ctx.lineTo(x0 + w, y0 + h - r);
  ctx.arcTo(x0 + w, y0 + h, x0 + w - r, y0 + h, r);
  ctx.lineTo(x0 + r, y0 + h);
  ctx.arcTo(x0, y0 + h, x0, y0 + h - r, r);
  ctx.lineTo(x0, y0 + r);
  ctx.arcTo(x0, y0, x0 + r, y0, r);
  ctx.closePath();
}

export const RinkCanvas: React.FC<RinkCanvasProps> = ({
  rink,
  videoWidth,
  videoHeight,
  frames,
  currentFrameIdx,
  fps,
  teamColors,
  overrides,
  selectedTrackId,
  onSelectTrack,
  showTrails,
  showSpeeds,
  showHeatmap,
  showRefs,
  showPuck,
  showCameraFov,
  highlightedTrackIds = null,
  overrideH = null,
  drawTool,
  drawColor,
  shapes,
  onAddShape,
  calibrating = false,
  awaitingRinkClick = false,
  activeLineId = null,
  draftPoints = [],
  onClickRinkLandmark,
  onMovePointRink,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [draftShape, setDraftShape] = useState<TelestrationShape | null>(null);
  const [hoverSnap, setHoverSnap] = useState<{ x: number; y: number; label: string } | null>(null);
  const [draggingPinIdx, setDraggingPinIdx] = useState<number | null>(null);

  const getEffectiveTeam = (p: PlayerFrame): TeamKey => {
    const ov = overrides.team_overrides[String(p.id)];
    return ov ?? p.team;
  };

  const clientToRink = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    const xPx = e.clientX - rect.left;
    const yPx = e.clientY - rect.top;
    const drawW = rect.width - PAD * 2;
    const drawH = rect.height - PAD * 2;
    const x = Math.max(0, Math.min(rink.length_m, ((xPx - PAD) / drawW) * rink.length_m));
    const y = Math.max(0, Math.min(rink.width_m, ((yPx - PAD) / drawH) * rink.width_m));
    return { x, y };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pt = clientToRink(e);
    if (calibrating) {
      // Allow dragging an existing placed rink pin to reposition/resnap it!
      if (!awaitingRinkClick && onMovePointRink) {
        for (let i = 0; i < draftPoints.length; i++) {
          if (Math.hypot(draftPoints[i].rink_x - pt.x, draftPoints[i].rink_y - pt.y) < 1.8) {
            (e.target as HTMLCanvasElement).setPointerCapture(e.pointerId);
            setDraggingPinIdx(i);
            return;
          }
        }
      }
      if (awaitingRinkClick && onClickRinkLandmark) {
        const snapped = snapToLandmark(pt.x, pt.y, 1.8);
        onClickRinkLandmark(snapped.x, snapped.y, snapped.label);
      }
      return;
    }
    if (drawTool === "select") {
      const frame = frames[currentFrameIdx];
      if (!frame || !frame.valid) return;
      let bestId: number | null = null;
      let bestDist = 2.0; // 2 meters hit radius
      for (const p of frame.players) {
        if (!showRefs && p.role === "referee") continue;
        const d = Math.hypot(p.x - pt.x, p.y - pt.y);
        if (d < bestDist) {
          bestDist = d;
          bestId = p.id;
        }
      }
      onSelectTrack(bestId);
      return;
    }

    (e.target as HTMLCanvasElement).setPointerCapture(e.pointerId);
    setDraftShape({
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      tool: drawTool,
      color: drawColor,
      points: [pt, pt],
    });
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (calibrating) {
      const pt = clientToRink(e);
      if (draggingPinIdx !== null && onMovePointRink) {
        const snapped = snapToLandmark(pt.x, pt.y, 1.8);
        setHoverSnap({ x: snapped.x, y: snapped.y, label: snapped.label });
        onMovePointRink(draggingPinIdx, snapped.x, snapped.y, snapped.label);
        return;
      }
      if (awaitingRinkClick) {
        const snapped = snapToLandmark(pt.x, pt.y, 1.8);
        setHoverSnap({ x: snapped.x, y: snapped.y, label: snapped.label });
      } else {
        setHoverSnap(null);
      }
      return;
    }
    if (!draftShape) return;
    const pt = clientToRink(e);
    setDraftShape((prev) => {
      if (!prev) return null;
      if (prev.tool === "freehand") {
        const last = prev.points[prev.points.length - 1];
        if (Math.hypot(pt.x - last.x, pt.y - last.y) < 0.25) return prev;
        return { ...prev, points: [...prev.points, pt] };
      }
      return { ...prev, points: [prev.points[0], pt] };
    });
  };

  const handlePointerUp = () => {
    if (draggingPinIdx !== null) {
      setDraggingPinIdx(null);
      setHoverSnap(null);
      return;
    }
    if (!draftShape) return;
    const p0 = draftShape.points[0];
    const p1 = draftShape.points[draftShape.points.length - 1];
    if (Math.hypot(p1.x - p0.x, p1.y - p0.y) > 0.4) {
      onAddShape(draftShape);
    }
    setDraftShape(null);
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const W = rect.width;
    const H = rect.height;
    const drawW = W - PAD * 2;
    const drawH = H - PAD * 2;
    const sx = drawW / rink.length_m;
    const sy = drawH / rink.width_m;
    const s = Math.min(sx, sy);

    const mx = (x: number) => PAD + x * sx;
    const my = (y: number) => PAD + y * sy;

    // Clear background
    ctx.fillStyle = "#0d1422";
    ctx.fillRect(0, 0, W, H);

    // Clip to rounded IIHF rink
    const rPx = rink.corner_radius_m * s;
    ctx.save();
    drawRoundedRinkPath(ctx, PAD, PAD, drawW, drawH, rPx);

    // Crisp icy radial gradient
    const iceGrad = ctx.createRadialGradient(
      W * 0.5,
      H * 0.5,
      drawH * 0.1,
      W * 0.5,
      H * 0.5,
      drawW * 0.65
    );
    iceGrad.addColorStop(0, "#f4f9fd");
    iceGrad.addColorStop(1, "#dbe9f4");
    ctx.fillStyle = iceGrad;
    ctx.fill();
    ctx.clip();

    // Optional heatmap layer (density of home/away skaters across clip)
    if (showHeatmap && frames.length > 0) {
      const step = Math.max(1, Math.floor(frames.length / 220));
      for (let i = 0; i < frames.length; i += step) {
        const f = frames[i];
        if (!f.valid) continue;
        for (const p of f.players) {
          if (p.role !== "player") continue;
          const team = getEffectiveTeam(p);
          const col = team === "home" ? "rgba(239,68,68,0.06)" : "rgba(14,165,233,0.06)";
          const g = ctx.createRadialGradient(mx(p.x), my(p.y), 1, mx(p.x), my(p.y), 2.8 * s);
          g.addColorStop(0, col);
          g.addColorStop(1, "rgba(0,0,0,0)");
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.arc(mx(p.x), my(p.y), 2.8 * s, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Goal lines (red)
    ctx.strokeStyle = "rgba(220, 38, 38, 0.78)";
    ctx.lineWidth = Math.max(1.5, 0.08 * s);
    for (const gx of [rink.goal_line_m, rink.length_m - rink.goal_line_m]) {
      ctx.beginPath();
      ctx.moveTo(mx(gx), my(0));
      ctx.lineTo(mx(gx), my(rink.width_m));
      ctx.stroke();
    }

    // Goaltender trapezoids
    ctx.strokeStyle = "rgba(220, 38, 38, 0.5)";
    ctx.lineWidth = 1.2;
    const drawTrapezoid = (endX: number, glX: number) => {
      ctx.beginPath();
      ctx.moveTo(mx(endX), my(15 - 4.25));
      ctx.lineTo(mx(glX), my(15 - 3.35));
      ctx.moveTo(mx(endX), my(15 + 4.25));
      ctx.lineTo(mx(glX), my(15 + 3.35));
      ctx.stroke();
    };
    drawTrapezoid(0, rink.goal_line_m);
    drawTrapezoid(rink.length_m, rink.length_m - rink.goal_line_m);

    // Blue lines
    ctx.strokeStyle = "rgba(37, 99, 235, 0.85)";
    ctx.lineWidth = Math.max(3, 0.3 * s);
    for (const bx of [rink.blue_line_m, rink.length_m - rink.blue_line_m]) {
      ctx.beginPath();
      ctx.moveTo(mx(bx), my(0));
      ctx.lineTo(mx(bx), my(rink.width_m));
      ctx.stroke();
    }

    // Center red line
    ctx.strokeStyle = "rgba(220, 38, 38, 0.85)";
    ctx.lineWidth = Math.max(3, 0.3 * s);
    ctx.beginPath();
    ctx.moveTo(mx(30), my(0));
    ctx.lineTo(mx(30), my(rink.width_m));
    ctx.stroke();

    // Center circle & dot
    ctx.strokeStyle = "rgba(37, 99, 235, 0.78)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(mx(30), my(15), 4.5 * s, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = "rgba(37, 99, 235, 0.9)";
    ctx.beginPath();
    ctx.arc(mx(30), my(15), 0.35 * s, 0, Math.PI * 2);
    ctx.fill();

    // Referee crease at near boards (y = 30)
    ctx.strokeStyle = "rgba(220, 38, 38, 0.65)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(mx(30), my(30), 3.0 * s, Math.PI, Math.PI * 2);
    ctx.stroke();

    // Goal creases (blue semi-circle) & goal nets
    const drawGoalCrease = (glX: number, dir: number) => {
      ctx.fillStyle = "rgba(56, 189, 248, 0.28)";
      ctx.strokeStyle = "rgba(220, 38, 38, 0.75)";
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.arc(
        mx(glX),
        my(15),
        1.8 * s,
        dir > 0 ? -Math.PI / 2 : Math.PI / 2,
        dir > 0 ? Math.PI / 2 : (3 * Math.PI) / 2
      );
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      // Goal net box behind goal line
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 2;
      const netDepth = 1.1 * dir;
      ctx.strokeRect(
        mx(dir > 0 ? glX - 1.1 : glX),
        my(15 - 0.915),
        Math.abs(netDepth * sx),
        1.83 * sy
      );
    };
    drawGoalCrease(rink.goal_line_m, 1);
    drawGoalCrease(rink.length_m - rink.goal_line_m, -1);

    // 4 end-zone faceoff circles + dots + hash marks
    const endDots: [number, number][] = [
      [10, 8],
      [10, 22],
      [50, 8],
      [50, 22],
    ];
    ctx.strokeStyle = "rgba(220, 38, 38, 0.7)";
    ctx.lineWidth = 1.3;
    for (const [dx, dy] of endDots) {
      ctx.beginPath();
      ctx.arc(mx(dx), my(dy), 4.5 * s, 0, Math.PI * 2);
      ctx.stroke();

      // Hash marks
      for (const hx of [dx - 0.86, dx + 0.86]) {
        ctx.beginPath();
        ctx.moveTo(mx(hx), my(dy - 4.5));
        ctx.lineTo(mx(hx), my(dy - 5.1));
        ctx.moveTo(mx(hx), my(dy + 4.5));
        ctx.lineTo(mx(hx), my(dy + 5.1));
        ctx.stroke();
      }

      ctx.fillStyle = "rgba(220, 38, 38, 0.85)";
      ctx.beginPath();
      ctx.arc(mx(dx), my(dy), 0.35 * s, 0, Math.PI * 2);
      ctx.fill();
    }

    // 4 neutral-zone faceoff dots
    const nzDots: [number, number][] = [
      [rink.blue_line_m + 1.5, 8],
      [rink.blue_line_m + 1.5, 22],
      [rink.length_m - rink.blue_line_m - 1.5, 8],
      [rink.length_m - rink.blue_line_m - 1.5, 22],
    ];
    ctx.fillStyle = "rgba(220, 38, 38, 0.85)";
    for (const [dx, dy] of nzDots) {
      ctx.beginPath();
      ctx.arc(mx(dx), my(dy), 0.35 * s, 0, Math.PI * 2);
      ctx.fill();
    }

    // --- Exact Visible Ice Portion (Camera Frustum Polygon) ---
    const frame = frames[currentFrameIdx];
    const activeH = overrideH ?? (frame?.valid ? frame.H_r2i ?? null : null);
    if ((showCameraFov || calibrating) && activeH && activeH.length === 9) {
      const fovPoly = computeVisibleIcePolygon(activeH, videoWidth, videoHeight);
      if (fovPoly && fovPoly.length >= 3) {
        ctx.save();
        // Darken the OFF-SCREEN ice subtly using even-odd fill rule so the visible area pops clearly!
        ctx.beginPath();
        ctx.rect(PAD, PAD, drawW, drawH);
        ctx.moveTo(mx(fovPoly[0].x), my(fovPoly[0].y));
        for (let k = 1; k < fovPoly.length; k++) {
          ctx.lineTo(mx(fovPoly[k].x), my(fovPoly[k].y));
        }
        ctx.closePath();
        ctx.fillStyle = "rgba(15, 23, 42, 0.30)";
        ctx.fill("evenodd");

        // Crisp glowing cyan border around the exact visible ice portion
        ctx.beginPath();
        ctx.moveTo(mx(fovPoly[0].x), my(fovPoly[0].y));
        for (let k = 1; k < fovPoly.length; k++) {
          ctx.lineTo(mx(fovPoly[k].x), my(fovPoly[k].y));
        }
        ctx.closePath();
        ctx.strokeStyle = overrideH ? "rgba(249, 115, 22, 0.9)" : "rgba(14, 165, 233, 0.85)";
        ctx.lineWidth = overrideH ? 2.5 : 2;
        if (overrideH) ctx.setLineDash([6, 4]);
        ctx.stroke();
        ctx.restore();
      }
    }

    // Highlight active official rink line when in Line Calibration Mode
    if (calibrating && activeLineId) {
      const lineSegments: Record<string, [number, number, number, number]> = {
        left_goal: [rink.goal_line_m, 1.29, rink.goal_line_m, 28.71],
        left_blue: [rink.blue_line_m, 0, rink.blue_line_m, 30],
        center_red: [30, 0, 30, 30],
        right_blue: [60 - rink.blue_line_m, 0, 60 - rink.blue_line_m, 30],
        right_goal: [60 - rink.goal_line_m, 1.29, 60 - rink.goal_line_m, 28.71],
        far_boards: [8.5, 0, 51.5, 0],
        near_boards: [8.5, 30, 51.5, 30],
      };
      const seg = lineSegments[activeLineId];
      if (seg) {
        ctx.save();
        ctx.strokeStyle = "#f97316";
        ctx.lineWidth = 5;
        ctx.globalAlpha = 0.75;
        ctx.beginPath();
        ctx.moveTo(mx(seg[0]), my(seg[1]));
        ctx.lineTo(mx(seg[2]), my(seg[3]));
        ctx.stroke();
        ctx.restore();
      }
    }

    // --- Skating Trails ---
    if (showTrails && frame && frame.valid) {
      const trailFrames = Math.round(fps * 1.4);
      const startIdx = Math.max(0, currentFrameIdx - trailFrames);
      const trailMap = new Map<number, { x: number; y: number; team: TeamKey }[]>();
      const puckTrail: { x: number; y: number }[] = [];

      for (let i = startIdx; i <= currentFrameIdx; i++) {
        const f = frames[i];
        if (!f || !f.valid || f.segment !== frame.segment) continue;
        for (const p of f.players) {
          if (!showRefs && p.role === "referee") continue;
          const arr = trailMap.get(p.id) ?? [];
          arr.push({ x: p.x, y: p.y, team: getEffectiveTeam(p) });
          trailMap.set(p.id, arr);
        }
        if (f.puck) {
          puckTrail.push({ x: f.puck.x, y: f.puck.y });
        }
      }

      // Player trails
      for (const [tid, pts] of trailMap.entries()) {
        if (pts.length < 2) continue;
        const baseCol = teamColors[pts[pts.length - 1].team] || "#94a3b8";
        const isSel = selectedTrackId === tid;
        ctx.strokeStyle = baseCol;
        ctx.globalAlpha = isSel ? 0.85 : 0.38;
        ctx.lineWidth = isSel ? 3 : 2;
        ctx.beginPath();
        ctx.moveTo(mx(pts[0].x), my(pts[0].y));
        for (let k = 1; k < pts.length; k++) {
          ctx.lineTo(mx(pts[k].x), my(pts[k].y));
        }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;

      // Puck trail
      if (showPuck && puckTrail.length >= 2) {
        ctx.strokeStyle = "#f97316";
        ctx.lineWidth = 2.5;
        ctx.globalAlpha = 0.7;
        ctx.beginPath();
        ctx.moveTo(mx(puckTrail[0].x), my(puckTrail[0].y));
        for (let k = 1; k < puckTrail.length; k++) {
          ctx.lineTo(mx(puckTrail[k].x), my(puckTrail[k].y));
        }
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
    }

    // --- Telestration Shapes ---
    const allShapes = draftShape ? [...shapes, draftShape] : shapes;
    for (const sh of allShapes) {
      if (sh.points.length < 2) continue;
      ctx.save();
      ctx.strokeStyle = sh.color;
      ctx.fillStyle = sh.color;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";

      const p0 = sh.points[0];
      const p1 = sh.points[sh.points.length - 1];

      if (sh.tool === "arrow") {
        const x0 = mx(p0.x),
          y0 = my(p0.y),
          x1 = mx(p1.x),
          y1 = my(p1.y);
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();

        const angle = Math.atan2(y1 - y0, x1 - x0);
        const head = 12;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x1 - head * Math.cos(angle - 0.45), y1 - head * Math.sin(angle - 0.45));
        ctx.lineTo(x1 - head * Math.cos(angle + 0.45), y1 - head * Math.sin(angle + 0.45));
        ctx.closePath();
        ctx.fill();
      } else if (sh.tool === "freehand") {
        ctx.beginPath();
        ctx.moveTo(mx(sh.points[0].x), my(sh.points[0].y));
        for (let k = 1; k < sh.points.length; k++) {
          ctx.lineTo(mx(sh.points[k].x), my(sh.points[k].y));
        }
        ctx.stroke();
      } else if (sh.tool === "circle") {
        const rad = Math.hypot((p1.x - p0.x) * sx, (p1.y - p0.y) * sy);
        ctx.beginPath();
        ctx.arc(mx(p0.x), my(p0.y), rad, 0, Math.PI * 2);
        ctx.globalAlpha = 0.16;
        ctx.fill();
        ctx.globalAlpha = 0.9;
        ctx.stroke();
      }
      ctx.restore();
    }

    // --- Players & Puck ---
    if (frame && frame.valid) {
      for (const p of frame.players) {
        if (!showRefs && p.role === "referee") continue;
        const team = getEffectiveTeam(p);
        const fillCol = teamColors[team] || "#94a3b8";
        const isSelected = selectedTrackId === p.id;
        const isDimmed = Boolean(
          highlightedTrackIds && p.role === "player" && !highlightedTrackIds.has(p.id) && !isSelected
        );
        const px = mx(p.x);
        const py = my(p.y);
        const rad = p.role === "goaltender" ? Math.max(8, 0.92 * s) : Math.max(7, 0.78 * s);

        ctx.save();
        if (isDimmed) ctx.globalAlpha = 0.18;

        // Selection halo
        if (isSelected) {
          ctx.beginPath();
          ctx.arc(px, py, rad + 5, 0, Math.PI * 2);
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 2.5;
          ctx.stroke();
        }

        // Puck-carrier possession halo (highlights WHO carries the puck clearly!)
        const isCarrier =
          showPuck &&
          frame.puck &&
          frame.puck.mode === "carry" &&
          frame.puck.carrier_id === p.id;
        if (isCarrier) {
          ctx.save();
          ctx.beginPath();
          ctx.arc(px, py, rad + 5.5, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(249, 115, 22, 0.24)";
          ctx.fill();
          ctx.strokeStyle = "#f97316";
          ctx.lineWidth = 2.6;
          ctx.stroke();
          ctx.restore();
        }

        // Shadow
        ctx.beginPath();
        ctx.arc(px, py + 1.5, rad, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(15, 23, 42, 0.28)";
        ctx.fill();

        // Player dot
        ctx.beginPath();
        ctx.arc(px, py, rad, 0, Math.PI * 2);
        ctx.fillStyle = fillCol;
        ctx.fill();
        ctx.strokeStyle = p.role === "goaltender" ? "#0ea5e9" : "#0f172a";
        ctx.lineWidth = p.role === "goaltender" ? 2.6 : 1.8;
        ctx.stroke();

        // Clean player marker: only show manual jersey # (or G/R role badge) — hide noisy raw tracker IDs!
        const jersey = overrides.jersey_numbers[String(p.id)];
        const label = jersey
          ? jersey
          : p.role === "goaltender"
          ? "G"
          : p.role === "referee"
          ? "R"
          : "";
        if (label) {
          ctx.fillStyle = hexLuminance(fillCol) > 155 ? "#0f172a" : "#ffffff";
          ctx.font = `700 ${Math.max(9, Math.round(rad * 1.05))}px Inter, sans-serif`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(label, px, py + 0.5);
        }

        // Optional speed pill underneath
        if (showSpeeds && p.role === "player" && p.speed_kmh >= 2.0) {
          ctx.font = "600 9px ui-monospace, monospace";
          ctx.fillStyle = "#0f172a";
          ctx.fillText(`${Math.round(p.speed_kmh)}`, px, py + rad + 8);
        }
        ctx.restore();
      }

      // Puck (possession-first: tucked cleanly on carrier during carry, bold black+orange during pass/shot flight, green GOAL ring in net!)
      if (showPuck && frame.puck) {
        const px = mx(frame.puck.x);
        const py = my(frame.puck.y);
        const isGoal = frame.puck.mode === "goal";
        const isCarry = frame.puck.mode === "carry" && frame.puck.carrier_id != null;
        ctx.save();
        if (isGoal) {
          ctx.beginPath();
          ctx.arc(px, py, 10, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(34, 197, 94, 0.28)";
          ctx.fill();
          ctx.strokeStyle = "#22c55e";
          ctx.lineWidth = 2.4;
          ctx.stroke();

          ctx.fillStyle = "#09090b";
          ctx.beginPath();
          ctx.arc(px, py, 4.5, 0, Math.PI * 2);
          ctx.fill();
        } else if (isCarry) {
          ctx.fillStyle = "#09090b";
          ctx.strokeStyle = "#f97316";
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(px, py, 4.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        } else if (frame.puck.interpolated) {
          ctx.setLineDash([3, 3]);
          ctx.fillStyle = "rgba(9, 9, 11, 0.7)";
          ctx.strokeStyle = "#f97316";
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          ctx.arc(px, py, 5.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        } else {
          ctx.fillStyle = "#09090b";
          ctx.strokeStyle = "#f97316";
          ctx.lineWidth = 2.4;
          ctx.beginPath();
          ctx.arc(px, py, 5.8, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
        ctx.restore();
      }
    } else if (frame && !frame.valid) {
      // Non-main-cam / replay overlay banner
      ctx.fillStyle = "rgba(15, 23, 42, 0.55)";
      ctx.fillRect(PAD, PAD, drawW, drawH);
      ctx.fillStyle = "#f8fafc";
      ctx.font = "600 14px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("Replay / Close-Up Camera — 2D Tracking Paused", W * 0.5, H * 0.5);
    }

    ctx.restore();

    // Crisp outer rink boards outline
    drawRoundedRinkPath(ctx, PAD, PAD, drawW, drawH, rPx);
    ctx.strokeStyle = calibrating && awaitingRinkClick ? "#38bdf8" : "#334155";
    ctx.lineWidth = calibrating && awaitingRinkClick ? 3.5 : 3;
    ctx.stroke();

    // Calibration Mode: show snappable IIHF landmark targets + placed anchor pins
    if (calibrating) {
      for (const lm of IIHF_SNAP_LANDMARKS) {
        ctx.beginPath();
        ctx.arc(mx(lm.x), my(lm.y), 4.5, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(14, 165, 233, 0.25)";
        ctx.fill();
        ctx.strokeStyle = "rgba(2, 132, 199, 0.75)";
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }

      if (hoverSnap && awaitingRinkClick) {
        const hx = mx(hoverSnap.x);
        const hy = my(hoverSnap.y);
        ctx.beginPath();
        ctx.arc(hx, hy, 10, 0, Math.PI * 2);
        ctx.strokeStyle = "#f97316";
        ctx.lineWidth = 2.2;
        ctx.stroke();

        ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
        const tw = Math.min(220, hoverSnap.label.length * 6.8 + 14);
        const bx = Math.max(8, Math.min(W - tw - 8, hx - tw / 2));
        const by = hy > 36 ? hy - 28 : hy + 14;
        ctx.fillRect(bx, by, tw, 20);
        ctx.fillStyle = "#f8fafc";
        ctx.font = "600 11px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(hoverSnap.label, bx + tw / 2, by + 10);
      }

      draftPoints.forEach((pt, i) => {
        const px = mx(pt.rink_x);
        const py = my(pt.rink_y);
        ctx.beginPath();
        ctx.arc(px, py, 8, 0, Math.PI * 2);
        ctx.fillStyle = "#38bdf8";
        ctx.fill();
        ctx.strokeStyle = "#04131d";
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.fillStyle = "#04131d";
        ctx.font = "800 10px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(i + 1), px, py + 0.5);
      });
    }
  }, [
    rink,
    videoWidth,
    videoHeight,
    frames,
    currentFrameIdx,
    fps,
    teamColors,
    overrides,
    selectedTrackId,
    showTrails,
    showSpeeds,
    showHeatmap,
    showRefs,
    showPuck,
    showCameraFov,
    highlightedTrackIds,
    overrideH,
    shapes,
    draftShape,
    calibrating,
    awaitingRinkClick,
    activeLineId,
    draftPoints,
    hoverSnap,
    draggingPinIdx,
  ]);

  return (
    <div className="rink-canvas-wrap">
      <canvas
        ref={canvasRef}
        style={{
          cursor: calibrating
            ? awaitingRinkClick
              ? "crosshair"
              : "default"
            : drawTool === "select"
            ? "pointer"
            : "crosshair",
        }}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerLeave={() => setHoverSnap(null)}
      />
    </div>
  );
};

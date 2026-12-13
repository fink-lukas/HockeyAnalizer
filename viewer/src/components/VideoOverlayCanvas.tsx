import React, { useEffect, useRef, useState } from "react";
import { AnchorLine, AnchorPoint, ClipOverrides, FrameData, RinkMeta, TeamKey } from "../types";

export const RINK_LINE_OPTIONS: { id: string; label: string; color: string }[] = [
  { id: "left_blue", label: "Left Blue Line", color: "#3b82f6" },
  { id: "center_red", label: "Center Red Line", color: "#ef4444" },
  { id: "right_blue", label: "Right Blue Line", color: "#3b82f6" },
  { id: "left_goal", label: "Left Goal Line", color: "#dc2626" },
  { id: "right_goal", label: "Right Goal Line", color: "#dc2626" },
  { id: "far_boards", label: "Far Side Boards", color: "#10b981" },
  { id: "near_boards", label: "Near Side Boards", color: "#10b981" },
];

interface VideoOverlayCanvasProps {
  videoWidth: number;
  videoHeight: number;
  rink: RinkMeta;
  frame: FrameData | null;
  overrideH?: number[] | null;
  showIceGrid: boolean;
  showBoxes: boolean;
  teamColors: Record<TeamKey, string>;
  overrides: ClipOverrides;
  calibrating: boolean;
  calibSubMode: "point" | "line";
  activeLineId: string;
  pendingVideoPt: { x: number; y: number } | null;
  draftPoints: AnchorPoint[];
  draftLines: AnchorLine[];
  perPointErrs?: number[];
  onClickVideo: (imgX: number, imgY: number) => void;
  onMovePointVideo: (index: number, imgX: number, imgY: number) => void;
  onDeletePoint: (index: number) => void;
  onAddLine: (line: AnchorLine) => void;
  onMoveLineEndpoint: (lineIdx: number, end: 1 | 2, imgX: number, imgY: number) => void;
}

function projectPt(H: number[], x: number, y: number): [number, number] | null {
  const z = H[6] * x + H[7] * y + H[8];
  if (Math.abs(z) < 1e-6) return null;
  const px = (H[0] * x + H[1] * y + H[2]) / z;
  const py = (H[3] * x + H[4] * y + H[5]) / z;
  if (!Number.isFinite(px) || !Number.isFinite(py)) return null;
  return [px, py];
}

export const VideoOverlayCanvas: React.FC<VideoOverlayCanvasProps> = ({
  videoWidth,
  videoHeight,
  rink,
  frame,
  overrideH,
  showIceGrid,
  showBoxes,
  teamColors,
  overrides,
  calibrating,
  calibSubMode,
  activeLineId,
  pendingVideoPt,
  draftPoints,
  draftLines,
  perPointErrs = [],
  onClickVideo,
  onMovePointVideo,
  onDeletePoint,
  onAddLine,
  onMoveLineEndpoint,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [draggingPinIdx, setDraggingPinIdx] = useState<number | null>(null);
  const [draggingLineEnd, setDraggingLineEnd] = useState<{ idx: number; end: 1 | 2 } | null>(null);
  const [drawingLine, setDrawingLine] = useState<{ x1: number; y1: number; x2: number; y2: number } | null>(
    null
  );

  const clientToImg = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    const imgX = Math.max(0, Math.min(videoWidth, ((e.clientX - rect.left) / rect.width) * videoWidth));
    const imgY = Math.max(0, Math.min(videoHeight, ((e.clientY - rect.top) / rect.height) * videoHeight));
    return {
      imgX: Math.round(imgX * 10) / 10,
      imgY: Math.round(imgY * 10) / 10,
      cssX: e.clientX - rect.left,
      cssY: e.clientY - rect.top,
      sx: rect.width / Math.max(1, videoWidth),
      sy: rect.height / Math.max(1, videoHeight),
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!calibrating) return;
    const { imgX, imgY, cssX, cssY, sx, sy } = clientToImg(e);

    // Right-click deletes nearest pin
    if (e.button === 2) {
      e.preventDefault();
      for (let i = 0; i < draftPoints.length; i++) {
        if (Math.hypot(draftPoints[i].img_x * sx - cssX, draftPoints[i].img_y * sy - cssY) <= 14) {
          onDeletePoint(i);
          return;
        }
      }
      return;
    }

    // 1. Check if grabbing an existing placed pin to drag/adjust it
    for (let i = 0; i < draftPoints.length; i++) {
      if (Math.hypot(draftPoints[i].img_x * sx - cssX, draftPoints[i].img_y * sy - cssY) <= 13) {
        (e.target as HTMLCanvasElement).setPointerCapture(e.pointerId);
        setDraggingPinIdx(i);
        return;
      }
    }

    // 2. Check if grabbing an existing drawn line endpoint to adjust it
    for (let i = 0; i < draftLines.length; i++) {
      const ln = draftLines[i];
      if (Math.hypot(ln.img_x1 * sx - cssX, ln.img_y1 * sy - cssY) <= 12) {
        (e.target as HTMLCanvasElement).setPointerCapture(e.pointerId);
        setDraggingLineEnd({ idx: i, end: 1 });
        return;
      }
      if (Math.hypot(ln.img_x2 * sx - cssX, ln.img_y2 * sy - cssY) <= 12) {
        (e.target as HTMLCanvasElement).setPointerCapture(e.pointerId);
        setDraggingLineEnd({ idx: i, end: 2 });
        return;
      }
    }

    // 3. Otherwise place a new point or start drawing a new rink line
    if (calibSubMode === "line") {
      (e.target as HTMLCanvasElement).setPointerCapture(e.pointerId);
      setDrawingLine({ x1: imgX, y1: imgY, x2: imgX, y2: imgY });
    } else {
      onClickVideo(imgX, imgY);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!calibrating) return;
    if (draggingPinIdx !== null) {
      const { imgX, imgY } = clientToImg(e);
      onMovePointVideo(draggingPinIdx, imgX, imgY);
    } else if (draggingLineEnd !== null) {
      const { imgX, imgY } = clientToImg(e);
      onMoveLineEndpoint(draggingLineEnd.idx, draggingLineEnd.end, imgX, imgY);
    } else if (drawingLine !== null) {
      const { imgX, imgY } = clientToImg(e);
      setDrawingLine((prev) => (prev ? { ...prev, x2: imgX, y2: imgY } : null));
    }
  };

  const handlePointerUp = () => {
    if (draggingPinIdx !== null) {
      setDraggingPinIdx(null);
      return;
    }
    if (draggingLineEnd !== null) {
      setDraggingLineEnd(null);
      return;
    }
    if (drawingLine !== null) {
      const len = Math.hypot(drawingLine.x2 - drawingLine.x1, drawingLine.y2 - drawingLine.y1);
      if (len > 25) {
        onAddLine({
          line_id: activeLineId,
          img_x1: drawingLine.x1,
          img_y1: drawingLine.y1,
          img_x2: drawingLine.x2,
          img_y2: drawingLine.y2,
        });
      }
      setDrawingLine(null);
    }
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
    ctx.clearRect(0, 0, rect.width, rect.height);

    const sx = rect.width / Math.max(1, videoWidth);
    const sy = rect.height / Math.max(1, videoHeight);

    const activeH = overrideH ?? frame?.H_r2i ?? null;

    // 1. Live Projected IIHF Ice Grid
    if ((showIceGrid || calibrating) && activeH && activeH.length === 9) {
      const drawPolyline = (
        pts: [number, number][],
        color: string,
        width: number,
        dashed = false
      ) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        if (dashed) ctx.setLineDash([6, 4]);
        ctx.beginPath();
        let started = false;
        for (const [rx, ry] of pts) {
          const p = projectPt(activeH, rx, ry);
          if (!p) {
            started = false;
            continue;
          }
          const cx = p[0] * sx;
          const cy = p[1] * sy;
          if (cx < -rect.width || cx > rect.width * 2 || cy < -rect.height || cy > rect.height * 2) {
            started = false;
            continue;
          }
          if (!started) {
            ctx.moveTo(cx, cy);
            started = true;
          } else {
            ctx.lineTo(cx, cy);
          }
        }
        ctx.stroke();
        ctx.restore();
      };

      const sampleLine = (x0: number, y0: number, x1: number, y1: number, n = 28): [number, number][] => {
        const out: [number, number][] = [];
        for (let i = 0; i <= n; i++) {
          const t = i / n;
          out.push([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t]);
        }
        return out;
      };

      const sampleCircle = (cx: number, cy: number, r: number, n = 36): [number, number][] => {
        const out: [number, number][] = [];
        for (let i = 0; i <= n; i++) {
          const a = (i / n) * Math.PI * 2;
          out.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]);
        }
        return out;
      };

      const isPreview = Boolean(overrideH);
      const alpha = isPreview ? 0.92 : 0.68;

      drawPolyline(sampleLine(30, 0, 30, 30), `rgba(239, 68, 68, ${alpha})`, 2.2, isPreview);
      drawPolyline(sampleLine(rink.blue_line_m, 0, rink.blue_line_m, 30), `rgba(59, 130, 246, ${alpha})`, 2.2, isPreview);
      drawPolyline(sampleLine(60 - rink.blue_line_m, 0, 60 - rink.blue_line_m, 30), `rgba(59, 130, 246, ${alpha})`, 2.2, isPreview);
      drawPolyline(sampleLine(rink.goal_line_m, 1.29, rink.goal_line_m, 28.71), `rgba(239, 68, 68, ${alpha})`, 1.8, isPreview);
      drawPolyline(sampleLine(60 - rink.goal_line_m, 1.29, 60 - rink.goal_line_m, 28.71), `rgba(239, 68, 68, ${alpha})`, 1.8, isPreview);
      drawPolyline(sampleLine(8.5, 0, 51.5, 0), `rgba(16, 185, 129, ${alpha})`, 2, isPreview);
      drawPolyline(sampleLine(8.5, 30, 51.5, 30), `rgba(16, 185, 129, ${alpha})`, 2, isPreview);
      drawPolyline(sampleCircle(30, 15, 4.5), `rgba(59, 130, 246, ${alpha * 0.8})`, 1.5, isPreview);
      for (const [fx, fy] of [
        [10, 8],
        [10, 22],
        [50, 8],
        [50, 22],
      ]) {
        drawPolyline(sampleCircle(fx, fy, 4.5), `rgba(239, 68, 68, ${alpha * 0.7})`, 1.4, isPreview);
      }
      for (const [dx, dy] of [
        [30, 15],
        [10, 8],
        [10, 22],
        [50, 8],
        [50, 22],
        [rink.blue_line_m + 1.5, 8],
        [rink.blue_line_m + 1.5, 22],
        [60 - rink.blue_line_m - 1.5, 8],
        [60 - rink.blue_line_m - 1.5, 22],
      ]) {
        const p = projectPt(activeH, dx, dy);
        if (!p) continue;
        const cx = p[0] * sx;
        const cy = p[1] * sy;
        if (cx >= 0 && cx <= rect.width && cy >= 0 && cy <= rect.height) {
          ctx.fillStyle = "#facc15";
          ctx.beginPath();
          ctx.arc(cx, cy, 4, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // 2. Live Player Bounding Boxes
    if (showBoxes && !calibrating && frame && frame.valid) {
      for (const p of frame.players) {
        const [x1, y1, x2, y2] = p.bbox;
        const team = overrides.team_overrides[String(p.id)] ?? p.team;
        const col = teamColors[team] || "#94a3b8";
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.8;
        ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);

        const jersey = overrides.jersey_numbers[String(p.id)];
        if (jersey || p.role === "goaltender" || p.role === "referee") {
          const tag = jersey ? `#${jersey}` : p.role === "goaltender" ? "G" : "REF";
          ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
          ctx.fillRect(x1 * sx, Math.max(0, y1 * sy - 15), 32, 14);
          ctx.fillStyle = col;
          ctx.font = "700 10px ui-monospace, monospace";
          ctx.fillText(tag, x1 * sx + 3, Math.max(10, y1 * sy - 5));
        }
      }
    }

    // 3. Manual Calibration Drawn Rink Lines + Draggable Pins
    if (calibrating) {
      const allLines = drawingLine
        ? [
            ...draftLines,
            {
              line_id: activeLineId,
              img_x1: drawingLine.x1,
              img_y1: drawingLine.y1,
              img_x2: drawingLine.x2,
              img_y2: drawingLine.y2,
            },
          ]
        : draftLines;

      allLines.forEach((ln) => {
        const meta = RINK_LINE_OPTIONS.find((o) => o.id === ln.line_id);
        const col = meta?.color || "#f97316";
        const x1 = ln.img_x1 * sx;
        const y1 = ln.img_y1 * sy;
        const x2 = ln.img_x2 * sx;
        const y2 = ln.img_y2 * sy;

        ctx.save();
        ctx.strokeStyle = col;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();

        // Draggable handles at endpoints
        for (const [hx, hy] of [
          [x1, y1],
          [x2, y2],
        ]) {
          ctx.fillStyle = "#ffffff";
          ctx.strokeStyle = col;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(hx, hy, 5.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }

        // Line label pill at midpoint
        const mx = (x1 + x2) * 0.5;
        const my = (y1 + y2) * 0.5;
        const label = meta?.label || ln.line_id;
        ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
        ctx.fillRect(mx - 42, my - 10, 84, 18);
        ctx.fillStyle = "#f8fafc";
        ctx.font = "600 10px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, mx, my - 1);
        ctx.restore();
      });

      draftPoints.forEach((pt, i) => {
        const cx = pt.img_x * sx;
        const cy = pt.img_y * sy;
        const isDrag = draggingPinIdx === i;
        const errPx = perPointErrs[i];
        const pinColor = errPx !== undefined && errPx > 12 ? "#f97316" : "#38bdf8";

        ctx.save();
        if (isDrag) {
          // Translucent precision crosshair while dragging so user sees exact pixel underneath!
          ctx.strokeStyle = "#f97316";
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(cx, cy, 12, 0, Math.PI * 2);
          ctx.moveTo(cx - 18, cy);
          ctx.lineTo(cx - 4, cy);
          ctx.moveTo(cx + 4, cy);
          ctx.lineTo(cx + 18, cy);
          ctx.moveTo(cx, cy - 18);
          ctx.lineTo(cx, cy - 4);
          ctx.moveTo(cx, cy + 4);
          ctx.lineTo(cx, cy + 18);
          ctx.stroke();
        } else {
          ctx.fillStyle = pinColor;
          ctx.strokeStyle = "#04131d";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(cx, cy, 8, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = "#04131d";
          ctx.font = "800 10px Inter, sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(String(i + 1), cx, cy + 0.5);

          if (errPx !== undefined) {
            ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
            ctx.fillRect(cx + 10, cy - 8, 34, 15);
            ctx.fillStyle = errPx > 12 ? "#fb923c" : "#86efac";
            ctx.font = "600 9px ui-monospace, monospace";
            ctx.fillText(`${errPx}px`, cx + 27, cy);
          }
        }
        ctx.restore();
      });

      if (pendingVideoPt) {
        const cx = pendingVideoPt.x * sx;
        const cy = pendingVideoPt.y * sy;
        ctx.strokeStyle = "#f97316";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cx, cy, 9, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(cx - 14, cy);
        ctx.lineTo(cx + 14, cy);
        ctx.moveTo(cx, cy - 14);
        ctx.lineTo(cx, cy + 14);
        ctx.stroke();
      }
    }
  }, [
    videoWidth,
    videoHeight,
    rink,
    frame,
    overrideH,
    showIceGrid,
    showBoxes,
    teamColors,
    overrides,
    calibrating,
    calibSubMode,
    activeLineId,
    pendingVideoPt,
    draftPoints,
    draftLines,
    perPointErrs,
    draggingPinIdx,
    drawingLine,
  ]);

  return (
    <canvas
      ref={canvasRef}
      onContextMenu={(e) => {
        if (calibrating) e.preventDefault();
      }}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      style={{
        position: "absolute",
        inset: 0,
        width: "100%",
        height: "100%",
        pointerEvents: calibrating ? "auto" : "none",
        cursor: calibrating ? (draggingPinIdx !== null ? "grabbing" : "crosshair") : "default",
      }}
    />
  );
};

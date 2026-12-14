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
  showPuck: boolean;
  showSpeeds?: boolean;
  selectedTrackId?: number | null;
  highlightedTrackIds?: Set<number> | null;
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
  pinningAd?: boolean;
  onPinAdBox?: (x1: number, y1: number, x2: number, y2: number) => void;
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
  showPuck,
  showSpeeds = false,
  selectedTrackId = null,
  highlightedTrackIds = null,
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
  pinningAd = false,
  onPinAdBox,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [draggingPinIdx, setDraggingPinIdx] = useState<number | null>(null);
  const [draggingLineEnd, setDraggingLineEnd] = useState<{ idx: number; end: 1 | 2 } | null>(null);
  const [drawingLine, setDrawingLine] = useState<{ x1: number; y1: number; x2: number; y2: number } | null>(
    null
  );
  const [drawingAdBox, setDrawingAdBox] = useState<{ x1: number; y1: number; x2: number; y2: number } | null>(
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
    if (pinningAd) {
      if (e.button !== 0) return;
      const { imgX, imgY } = clientToImg(e);
      (e.target as HTMLCanvasElement).setPointerCapture(e.pointerId);
      setDrawingAdBox({ x1: imgX, y1: imgY, x2: imgX, y2: imgY });
      return;
    }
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
    if (pinningAd && drawingAdBox !== null) {
      const { imgX, imgY } = clientToImg(e);
      setDrawingAdBox((prev) => (prev ? { ...prev, x2: imgX, y2: imgY } : null));
      return;
    }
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
    if (pinningAd && drawingAdBox !== null) {
      const x1 = Math.min(drawingAdBox.x1, drawingAdBox.x2);
      const y1 = Math.min(drawingAdBox.y1, drawingAdBox.y2);
      const x2 = Math.max(drawingAdBox.x1, drawingAdBox.x2);
      const y2 = Math.max(drawingAdBox.y1, drawingAdBox.y2);
      setDrawingAdBox(null);
      if (x2 - x1 >= 24 && y2 - y1 >= 16 && onPinAdBox) {
        onPinAdBox(x1, y1, x2, y2);
      }
      return;
    }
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
        const isSelected = selectedTrackId === p.id;
        const isDimmed = Boolean(
          highlightedTrackIds && p.role === "player" && !highlightedTrackIds.has(p.id) && !isSelected
        );

        ctx.save();
        if (isDimmed) ctx.globalAlpha = 0.2;

        if (isSelected) {
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 3.2;
          ctx.strokeRect(x1 * sx - 2, y1 * sy - 2, (x2 - x1) * sx + 4, (y2 - y1) * sy + 4);
        }

        ctx.strokeStyle = col;
        ctx.lineWidth = isSelected ? 2 : 1.8;
        ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);

        const jersey = overrides.jersey_numbers[String(p.id)];
        const baseTag = jersey
          ? `#${jersey}`
          : p.role === "goaltender"
          ? "G"
          : p.role === "referee"
          ? "REF"
          : isSelected || (showSpeeds && p.role === "player")
          ? `ID ${p.id}`
          : "";
        const showSpd = (showSpeeds || isSelected) && p.role === "player" && (isSelected || p.speed_kmh >= 2.0);
        if (baseTag || showSpd) {
          const tag = showSpd
            ? baseTag
              ? `${baseTag} · ${Math.round(p.speed_kmh)} km/h`
              : `${Math.round(p.speed_kmh)} km/h`
            : baseTag;
          ctx.font = "700 10px ui-monospace, monospace";
          const tw = Math.max(26, ctx.measureText(tag).width + 8);
          const ty = Math.max(0, y1 * sy - 16);
          ctx.fillStyle = isSelected ? "rgba(14, 116, 144, 0.92)" : "rgba(15, 23, 42, 0.82)";
          ctx.fillRect(x1 * sx, ty, tw, 15);
          ctx.fillStyle = isSelected ? "#e0f2fe" : col;
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(tag, x1 * sx + 4, ty + 8);
        }
        ctx.restore();
      }
    }

    // 2b. Live Puck Boundary Box + Detection Status Pill
    if (showPuck && !calibrating && frame) {
      const pk = frame.puck;
      const isGoal = pk?.mode === "goal";
      const isDetected = Boolean(pk && !pk.interpolated && !isGoal);

      if (isDetected && pk) {
        let bx = 0;
        let by = 0;
        let bw = 0;
        let bh = 0;
        let hasBox = false;

        if (pk.bbox && pk.bbox.length === 4) {
          const [x1, y1, x2, y2] = pk.bbox;
          const cx = ((x1 + x2) * 0.5) * sx;
          const cy = ((y1 + y2) * 0.5) * sy;
          bw = Math.max(22, (x2 - x1) * sx + 10);
          bh = Math.max(22, (y2 - y1) * sy + 10);
          bx = cx - bw * 0.5;
          by = cy - bh * 0.5;
          hasBox = true;
        } else if (activeH && activeH.length === 9) {
          const proj = projectPt(activeH, pk.x, pk.y);
          if (proj) {
            bw = 22;
            bh = 22;
            bx = proj[0] * sx - bw * 0.5;
            by = proj[1] * sy - bh * 0.5;
            hasBox = true;
          }
        }

        if (hasBox) {
          ctx.save();
          // Subtle dark outer halo so orange box pops on both bright ice & dark boards
          ctx.strokeStyle = "rgba(2, 6, 23, 0.85)";
          ctx.lineWidth = 4.2;
          ctx.strokeRect(bx, by, bw, bh);

          // High-visibility bright orange boundary over detected puck
          ctx.strokeStyle = "#f97316";
          ctx.lineWidth = 2.2;
          ctx.strokeRect(bx, by, bw, bh);

          // Corner bracket accents for instant readability
          const label = `PUCK ${Math.round((pk.conf || 0) * 100)}%`;
          ctx.font = "700 10px ui-monospace, monospace";
          const tw = ctx.measureText(label).width + 8;
          const ly = Math.max(2, by - 16);
          ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
          ctx.fillRect(bx, ly, tw, 14);
          ctx.fillStyle = "#fb923c";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(label, bx + 4, ly + 7.5);
          ctx.restore();
        }
      }

      // Top-left Puck Detection Status Pill
      let pillText = "PUCK NOT DETECTED";
      let dotColor = "#ef4444";
      let borderColor = "rgba(239, 68, 68, 0.75)";
      let textColor = "#fecaca";

      if (isGoal) {
        pillText = "PUCK IN NET (GOAL)";
        dotColor = "#22c55e";
        borderColor = "rgba(34, 197, 94, 0.8)";
        textColor = "#bbf7d0";
      } else if (isDetected && pk) {
        const modeTag = pk.mode === "carry" ? "CARRY" : "FLIGHT";
        pillText = `PUCK DETECTED · ${modeTag} (${Math.round((pk.conf || 0) * 100)}%)`;
        dotColor = "#22c55e";
        borderColor = "rgba(34, 197, 94, 0.8)";
        textColor = "#dcfce7";
      } else if (pk && pk.interpolated) {
        const estTag = pk.mode === "carry" ? "ESTIMATED CARRY" : "INTERPOLATED";
        pillText = `PUCK NOT DETECTED · ${estTag}`;
        dotColor = "#f59e0b";
        borderColor = "rgba(245, 158, 11, 0.8)";
        textColor = "#fef3c7";
      }

      ctx.save();
      ctx.font = "700 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      const textW = ctx.measureText(pillText).width;
      const padX = 10;
      const dotR = 4;
      const pillW = padX * 2 + dotR * 2 + 7 + textW;
      const pillH = 24;
      const px = 10;
      const py = 10;

      ctx.fillStyle = "rgba(10, 15, 28, 0.84)";
      ctx.strokeStyle = borderColor;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.roundRect(px, py, pillW, pillH, 6);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = dotColor;
      ctx.beginPath();
      ctx.arc(px + padX + dotR, py + pillH * 0.5, dotR, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = textColor;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(pillText, px + padX + dotR * 2 + 7, py + pillH * 0.5 + 0.5);
      ctx.restore();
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

    // 4. Pin Permanent Ad Box Preview
    if (drawingAdBox) {
      const x = Math.min(drawingAdBox.x1, drawingAdBox.x2) * sx;
      const y = Math.min(drawingAdBox.y1, drawingAdBox.y2) * sy;
      const w = Math.abs(drawingAdBox.x2 - drawingAdBox.x1) * sx;
      const h = Math.abs(drawingAdBox.y2 - drawingAdBox.y1) * sy;
      ctx.save();
      ctx.fillStyle = "rgba(16, 185, 129, 0.16)";
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = "#34d399";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(x, y, w, h);
      ctx.restore();
    }
  }, [
    videoWidth,
    videoHeight,
    rink,
    frame,
    overrideH,
    showIceGrid,
    showBoxes,
    showPuck,
    showSpeeds,
    selectedTrackId,
    highlightedTrackIds,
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
    pinningAd,
    drawingAdBox,
  ]);

  const interactive = calibrating || pinningAd;
  return (
    <canvas
      ref={canvasRef}
      onContextMenu={(e) => {
        if (interactive) e.preventDefault();
      }}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      style={{
        position: "absolute",
        inset: 0,
        width: "100%",
        height: "100%",
        pointerEvents: interactive ? "auto" : "none",
        cursor: interactive ? (draggingPinIdx !== null ? "grabbing" : "crosshair") : "default",
      }}
    />
  );
};

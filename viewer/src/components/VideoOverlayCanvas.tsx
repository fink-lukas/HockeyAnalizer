import React, { useEffect, useRef } from "react";
import { AnchorPoint, ClipOverrides, FrameData, RinkMeta, TeamKey } from "../types";

interface VideoOverlayCanvasProps {
  videoWidth: number;
  videoHeight: number;
  rink: RinkMeta;
  frame: FrameData | null;
  overrideH?: number[] | null; // live preview H_r2i while placing calibration points
  showIceGrid: boolean;
  showBoxes: boolean;
  teamColors: Record<TeamKey, string>;
  overrides: ClipOverrides;
  calibrating: boolean;
  pendingVideoPt: { x: number; y: number } | null;
  draftPoints: AnchorPoint[];
  onClickVideo: (imgX: number, imgY: number) => void;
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
  pendingVideoPt,
  draftPoints,
  onClickVideo,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!calibrating) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const imgX = ((e.clientX - rect.left) / rect.width) * videoWidth;
    const imgY = ((e.clientY - rect.top) / rect.height) * videoHeight;
    onClickVideo(Math.round(imgX * 10) / 10, Math.round(imgY * 10) / 10);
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

    // 1. Live Projected IIHF Ice Grid (60fps, instant recalibration preview!)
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

      // Center red line
      drawPolyline(sampleLine(30, 0, 30, 30), `rgba(239, 68, 68, ${alpha})`, 2.2, isPreview);
      // Blue lines
      drawPolyline(sampleLine(rink.blue_line_m, 0, rink.blue_line_m, 30), `rgba(59, 130, 246, ${alpha})`, 2.2, isPreview);
      drawPolyline(sampleLine(60 - rink.blue_line_m, 0, 60 - rink.blue_line_m, 30), `rgba(59, 130, 246, ${alpha})`, 2.2, isPreview);
      // Goal lines
      drawPolyline(sampleLine(rink.goal_line_m, 1.29, rink.goal_line_m, 28.71), `rgba(239, 68, 68, ${alpha})`, 1.8, isPreview);
      drawPolyline(sampleLine(60 - rink.goal_line_m, 1.29, 60 - rink.goal_line_m, 28.71), `rgba(239, 68, 68, ${alpha})`, 1.8, isPreview);
      // Sidelines
      drawPolyline(sampleLine(8.5, 0, 51.5, 0), `rgba(16, 185, 129, ${alpha})`, 2, isPreview);
      drawPolyline(sampleLine(8.5, 30, 51.5, 30), `rgba(16, 185, 129, ${alpha})`, 2, isPreview);
      // Center + 4 end-zone faceoff circles
      drawPolyline(sampleCircle(30, 15, 4.5), `rgba(59, 130, 246, ${alpha * 0.8})`, 1.5, isPreview);
      for (const [fx, fy] of [
        [10, 8],
        [10, 22],
        [50, 8],
        [50, 22],
      ]) {
        drawPolyline(sampleCircle(fx, fy, 4.5), `rgba(239, 68, 68, ${alpha * 0.7})`, 1.4, isPreview);
      }
      // 9 faceoff dots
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

    // 2. Live Player Bounding Boxes & Speeds
    if (showBoxes && !calibrating && frame && frame.valid) {
      for (const p of frame.players) {
        const [x1, y1, x2, y2] = p.bbox;
        const team = overrides.team_overrides[String(p.id)] ?? p.team;
        const col = teamColors[team] || "#94a3b8";
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.8;
        ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);

        const jersey = overrides.jersey_numbers[String(p.id)];
        const tag = jersey ? `#${jersey}` : `#${p.id % 100}`;
        ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
        ctx.fillRect(x1 * sx, Math.max(0, y1 * sy - 15), 34, 14);
        ctx.fillStyle = col;
        ctx.font = "700 10px ui-monospace, monospace";
        ctx.fillText(tag, x1 * sx + 3, Math.max(10, y1 * sy - 5));
      }
    }

    // 3. Manual Calibration Crosshair Pins
    if (calibrating) {
      draftPoints.forEach((pt, i) => {
        const cx = pt.img_x * sx;
        const cy = pt.img_y * sy;
        ctx.strokeStyle = "#0ea5e9";
        ctx.fillStyle = "#38bdf8";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cx, cy, 7, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#04131d";
        ctx.stroke();

        ctx.fillStyle = "#04131d";
        ctx.font = "800 10px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(i + 1), cx, cy + 0.5);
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
    pendingVideoPt,
    draftPoints,
  ]);

  return (
    <canvas
      ref={canvasRef}
      onPointerDown={handlePointerDown}
      style={{
        position: "absolute",
        inset: 0,
        width: "100%",
        height: "100%",
        pointerEvents: calibrating ? "auto" : "none",
        cursor: calibrating ? "crosshair" : "default",
      }}
    />
  );
};

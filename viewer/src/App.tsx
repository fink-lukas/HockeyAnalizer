import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  BookmarkPlus,
  Check,
  Circle,
  Crosshair,
  Eye,
  Filter,
  Flame,
  Gauge,
  Grid,
  MapPin,
  MousePointer2,
  Pause,
  Pencil,
  Play,
  RotateCcw,
  SkipBack,
  SkipForward,
  Square,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { RinkCanvas } from "./components/RinkCanvas";
import { RINK_LINE_OPTIONS, VideoOverlayCanvas } from "./components/VideoOverlayCanvas";
import {
  AnchorLine,
  AnchorPoint,
  ArenaProfile,
  ClipListItem,
  ClipOverrides,
  DrawTool,
  FrameData,
  TeamKey,
  TelestrationShape,
  TracksPayload,
  Tripod3D,
} from "./types";

const DRAW_COLORS = ["#f97316", "#22c55e", "#0ea5e9", "#eab308", "#ec4899"];

const HealthTimelineBar: React.FC<{
  frames: FrameData[];
  currentFrameIdx: number;
  onSeek: (idx: number) => void;
}> = ({ frames, currentFrameIdx, onSeek }) => {
  const barRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = barRef.current;
    if (!canvas || frames.length === 0) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const W = rect.width;
    const H = rect.height;
    ctx.fillStyle = "#161f30";
    ctx.fillRect(0, 0, W, H);

    const n = frames.length;
    const step = Math.max(1, Math.floor(n / Math.max(1, W)));
    for (let i = 0; i < n; i += step) {
      const f = frames[i];
      const x0 = (i / n) * W;
      const w = Math.max(1.5, ((i + step) / n) * W - x0);
      const st = f.health?.status ?? (f.valid ? (f.interpolated_h ? "warn" : "good") : "bad");
      if (st === "good") ctx.fillStyle = "#22c55e";
      else if (st === "warn") ctx.fillStyle = "#f59e0b";
      else ctx.fillStyle = "#ef4444";
      ctx.fillRect(x0, 2, w, H - 4);
    }

    // Draw manual anchor pins in bright cyan
    for (let i = 0; i < n; i++) {
      if (frames[i].manual_anchor) {
        const x = (i / n) * W;
        ctx.fillStyle = "#38bdf8";
        ctx.fillRect(x - 1.5, 0, 3, H);
      }
    }

    // Current playhead marker
    const px = (currentFrameIdx / Math.max(1, n - 1)) * W;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(px - 1, 0, 2, H);
  }, [frames, currentFrameIdx]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeek(Math.round(frac * Math.max(0, frames.length - 1)));
  };

  return (
    <canvas
      ref={barRef}
      onClick={handleClick}
      className="health-bar-canvas"
      title="Calibration health timeline: Green = verified, Amber = ad-locked/warn, Red = uncalibrated or physics anomaly, Cyan = manual anchor. Click to seek."
    />
  );
};

export default function App() {
  const [clips, setClips] = useState<ClipListItem[]>([]);
  const [activeClipId, setActiveClipId] = useState<string>("");
  const [data, setData] = useState<TracksPayload | null>(null);
  const [overrides, setOverrides] = useState<ClipOverrides>({
    team_overrides: {},
    team_names: {},
    team_colors: {},
    jersey_numbers: {},
  });

  const [showIceGrid, setShowIceGrid] = useState(true);
  const [showBoxes, setShowBoxes] = useState(true);
  const [currentFrameIdx, setCurrentFrameIdx] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);

  const [showTrails, setShowTrails] = useState(true);
  const [showSpeeds, setShowSpeeds] = useState(false);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [showRefs, setShowRefs] = useState(true);
  const [showPuck, setShowPuck] = useState(true);
  const [showCameraFov, setShowCameraFov] = useState(true);

  const [drawTool, setDrawTool] = useState<DrawTool>("select");
  const [drawColor, setDrawColor] = useState(DRAW_COLORS[0]);
  const [shapes, setShapes] = useState<TelestrationShape[]>([]);
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);
  const [showSpeedFilter, setShowSpeedFilter] = useState(false);
  const [speedTeamFilter, setSpeedTeamFilter] = useState<"all" | "home" | "away">("all");
  const [minSpeedFilter, setMinSpeedFilter] = useState<number>(0);
  const [isolateSpeedFiltered, setIsolateSpeedFiltered] = useState(false);

  // Manual Keyframe Anchor Calibration State (unlimited points + drawn lines + live preview!)
  const [calibrating, setCalibrating] = useState(false);
  const [calibSubMode, setCalibSubMode] = useState<"point" | "line">("point");
  const [activeLineId, setActiveLineId] = useState<string>("left_blue");
  const [pendingVideoPt, setPendingVideoPt] = useState<{ x: number; y: number } | null>(null);
  const [draftPoints, setDraftPoints] = useState<AnchorPoint[]>([]);
  const [draftLines, setDraftLines] = useState<AnchorLine[]>([]);
  const [previewH, setPreviewH] = useState<number[] | null>(null);
  const [previewErr, setPreviewErr] = useState<number | null>(null);
  const [previewPointErrs, setPreviewPointErrs] = useState<number[]>([]);
  const [previewTripod, setPreviewTripod] = useState<Tripod3D | null>(null);
  const [savingAnchor, setSavingAnchor] = useState(false);
  const [calibMsg, setCalibMsg] = useState<string | null>(null);

  // Arena Visual Memory State
  const [arenas, setArenas] = useState<ArenaProfile[]>([]);
  const [selectedArenaId, setSelectedArenaId] = useState<string>("");
  const [newArenaName, setNewArenaName] = useState<string>("");
  const [applyingArena, setApplyingArena] = useState(false);
  const [pinningAd, setPinningAd] = useState(false);
  const [pinAdLabel, setPinAdLabel] = useState<string>("");

  const [uploadJob, setUploadJob] = useState<{
    job_id: string;
    clip_id: string;
    status: string;
    stage: string;
    progress: number;
    detail: string;
    error?: string | null;
  } | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const fetchClips = useCallback(async (selectId?: string) => {
    const res = await fetch("/api/clips");
    if (!res.ok) return;
    const list: ClipListItem[] = await res.json();
    setClips(list);
    if (selectId) {
      setActiveClipId(selectId);
    } else if (list.length > 0) {
      setActiveClipId((prev) => prev || list[0].clip_id);
    }
  }, []);

  const fetchArenas = useCallback(async () => {
    const res = await fetch("/api/arenas");
    if (!res.ok) return;
    const list: ArenaProfile[] = await res.json();
    setArenas(list);
    if (list.length > 0) {
      setSelectedArenaId((prev) => prev || list[0].arena_id);
    }
  }, []);

  useEffect(() => {
    fetchClips();
    fetchArenas();
  }, [fetchClips, fetchArenas]);

  useEffect(() => {
    if (!activeClipId) return;
    let cancelled = false;
    fetch(`/api/clips/${activeClipId}/tracks`)
      .then((r) => r.json())
      .then((payload: TracksPayload) => {
        if (cancelled) return;
        setData(payload);
        setOverrides(
          payload.overrides ?? {
            team_overrides: {},
            team_names: {},
            team_colors: {},
            jersey_numbers: {},
          }
        );
        setCurrentFrameIdx(0);
        setSelectedTrackId(null);
        setIsolateSpeedFiltered(false);
        setShapes([]);
        setIsPlaying(false);
        setCalibrating(false);
        setDraftPoints([]);
        setDraftLines([]);
        setPendingVideoPt(null);
        setPreviewH(null);
        setPreviewPointErrs([]);
        setPreviewTripod(null);
        setCalibMsg(null);
      });
    return () => {
      cancelled = true;
    };
  }, [activeClipId]);

  useEffect(() => {
    if (!uploadJob || uploadJob.status === "done" || uploadJob.status === "error") return;
    const timer = window.setInterval(async () => {
      const res = await fetch(`/api/jobs/${uploadJob.job_id}`);
      if (!res.ok) return;
      const next = await res.json();
      setUploadJob(next);
      if (next.status === "done") {
        fetchClips(next.clip_id);
      }
    }, 900);
    return () => window.clearInterval(timer);
  }, [uploadJob, fetchClips]);

  useEffect(() => {
    const v = videoRef.current as
      | (HTMLVideoElement & {
          requestVideoFrameCallback?: (
            cb: (now: number, meta: { mediaTime: number }) => void
          ) => number;
          cancelVideoFrameCallback?: (handle: number) => void;
        })
      | null;
    if (!v || !data) return;

    const syncFromTime = (tSec: number) => {
      const idx = Math.max(
        0,
        Math.min(data.frames.length - 1, Math.round(tSec * data.fps))
      );
      setCurrentFrameIdx(idx);
    };

    const onSeeked = () => {
      if (!calibrating) syncFromTime(v.currentTime);
    };
    v.addEventListener("seeked", onSeeked);

    // Prefer requestVideoFrameCallback so boxes/rink track the exact composited video frame!
    if (typeof v.requestVideoFrameCallback === "function") {
      let handle = 0;
      let cancelled = false;
      const onFrame = (_now: number, meta: { mediaTime: number }) => {
        if (cancelled) return;
        if (!calibrating && !v.seeking) {
          syncFromTime(meta.mediaTime);
        }
        handle = v.requestVideoFrameCallback!(onFrame);
      };
      handle = v.requestVideoFrameCallback(onFrame);
      return () => {
        cancelled = true;
        v.removeEventListener("seeked", onSeeked);
        v.cancelVideoFrameCallback?.(handle);
      };
    }

    let raf = 0;
    const tick = () => {
      if (!calibrating && !v.seeking) {
        syncFromTime(v.currentTime);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => {
      v.removeEventListener("seeked", onSeeked);
      cancelAnimationFrame(raf);
    };
  }, [data, calibrating]);

  // Live debounced preview homography whenever >= 4 constraints (points + drawn lines) are placed or dragged!
  useEffect(() => {
    const totalConstraints = draftPoints.length + draftLines.length;
    if (!calibrating || !data || totalConstraints < 4) {
      setPreviewH(null);
      setPreviewErr(null);
      setPreviewPointErrs([]);
      setPreviewTripod(null);
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(() => {
      fetch("/api/preview-homography", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          width: data.width,
          height: data.height,
          points: draftPoints,
          lines: draftLines,
        }),
      })
        .then((r) => (r.ok ? r.json() : null))
        .then((res) => {
          if (cancelled) return;
          if (res?.H_r2i) {
            setPreviewH(res.H_r2i);
            setPreviewErr(res.reproj_err_px ?? null);
            setPreviewPointErrs(res.per_point_errs ?? []);
            setPreviewTripod(res.tripod_3d ?? null);
          } else {
            setPreviewH(null);
            setPreviewErr(null);
            setPreviewPointErrs([]);
            setPreviewTripod(null);
          }
        })
        .catch(() => {});
    }, 55);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [calibrating, data, draftPoints, draftLines]);

  const seekToFrame = useCallback(
    (idx: number) => {
      if (!data || !videoRef.current) return;
      const clamped = Math.max(0, Math.min(data.frames.length - 1, idx));
      videoRef.current.currentTime = (clamped + 0.15) / data.fps;
      setCurrentFrameIdx(clamped);
    },
    [data]
  );

  const togglePlay = useCallback(() => {
    if (calibrating) return;
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      v.play();
      setIsPlaying(true);
    } else {
      v.pause();
      setIsPlaying(false);
    }
  }, [calibrating]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLSelectElement ||
        e.target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        videoRef.current?.pause();
        setIsPlaying(false);
        seekToFrame(currentFrameIdx + (e.shiftKey ? 10 : 1));
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        videoRef.current?.pause();
        setIsPlaying(false);
        seekToFrame(currentFrameIdx - (e.shiftKey ? 10 : 1));
      } else if (e.code === "Escape" && calibrating) {
        setCalibrating(false);
        setPendingVideoPt(null);
        setDraftPoints([]);
        setPreviewH(null);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [togglePlay, seekToFrame, currentFrameIdx, calibrating]);

  const persistOverrides = useCallback(
    async (next: ClipOverrides) => {
      setOverrides(next);
      if (!activeClipId) return;
      await fetch(`/api/clips/${activeClipId}/overrides`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(next),
      });
    },
    [activeClipId]
  );

  const startCalibrating = () => {
    videoRef.current?.pause();
    setIsPlaying(false);
    setCalibrating(true);
    setPendingVideoPt(null);
    setCalibMsg(null);
    const existing = data?.anchors?.find((a) => a.frame === currentFrameIdx);
    setDraftPoints(existing ? existing.points : []);
    setDraftLines(existing?.lines ? existing.lines : []);
  };

  const handleApplyAnchor = async () => {
    if (!data || !activeClipId || draftPoints.length + draftLines.length < 4) return;
    setSavingAnchor(true);
    setCalibMsg(null);
    try {
      const res = await fetch(`/api/clips/${activeClipId}/anchors`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ frame: currentFrameIdx, points: draftPoints, lines: draftLines }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Recalibration failed" }));
        setCalibMsg(err.detail || "Recalibration failed");
        return;
      }
      const updated: TracksPayload = await res.json();
      setData(updated);
      setCalibrating(false);
      setPendingVideoPt(null);
      setDraftPoints([]);
      setDraftLines([]);
      setPreviewH(null);
      setPreviewPointErrs([]);
      setPreviewTripod(null);
      setCalibMsg(
        `Anchor locked at F${currentFrameIdx} — recalibrated shot in ${updated.summary.recalibrate_ms ?? 0}ms!`
      );
      fetchClips(activeClipId);
    } finally {
      setSavingAnchor(false);
    }
  };

  const handleDeleteAnchor = async (frameIdx: number) => {
    if (!activeClipId) return;
    const res = await fetch(`/api/clips/${activeClipId}/anchors/${frameIdx}`, {
      method: "DELETE",
    });
    if (res.ok) {
      const updated: TracksPayload = await res.json();
      setData(updated);
      setCalibMsg(`Removed manual anchor at F${frameIdx}`);
      fetchClips(activeClipId);
    } else {
      const err = await res.json().catch(() => ({ detail: `Failed to remove anchor at F${frameIdx}` }));
      setCalibMsg(err.detail || `Failed to remove anchor at F${frameIdx}`);
    }
  };

  const jumpToNextIssue = () => {
    if (!data) return;
    const n = data.frames.length;
    // Find next frame (skipping a 1-second window around current frame) with warn/bad health
    const skip = Math.round(data.fps * 0.8);
    for (let offset = skip; offset < n; offset++) {
      const idx = (currentFrameIdx + offset) % n;
      const st = data.frames[idx].health?.status;
      if (st === "bad" || st === "warn") {
        videoRef.current?.pause();
        setIsPlaying(false);
        seekToFrame(idx);
        return;
      }
    }
  };

  const handleSaveFrameToArena = async () => {
    if (!data || !activeClipId) return;
    const arenaName =
      newArenaName.trim() ||
      arenas.find((a) => a.arena_id === selectedArenaId)?.name ||
      activeClipId;
    const res = await fetch("/api/arenas/add-view", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        arena_name: arenaName,
        clip_id: activeClipId,
        frame: currentFrameIdx,
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Failed to save arena view" }));
      setCalibMsg(err.detail || "Failed to save arena view");
      return;
    }
    const meta: ArenaProfile = await res.json();
    setNewArenaName("");
    setSelectedArenaId(meta.arena_id);
    await fetchArenas();
    setCalibMsg(
      `Saved F${currentFrameIdx} to Arena Profile "${meta.name}" (${meta.view_count} views). Click "Apply Arena" to auto-calibrate the whole clip/game!`
    );
  };

  const handlePinAdBox = async (x1: number, y1: number, x2: number, y2: number) => {
    if (!data || !activeClipId) return;
    const arenaName =
      newArenaName.trim() ||
      arenas.find((a) => a.arena_id === selectedArenaId)?.name ||
      activeClipId;
    const res = await fetch("/api/arenas/add-ad", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        arena_name: arenaName,
        clip_id: activeClipId,
        frame: currentFrameIdx,
        x1,
        y1,
        x2,
        y2,
        label: pinAdLabel.trim() || `Ad F${currentFrameIdx}`,
      }),
    });
    setPinningAd(false);
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Failed to pin ad landmark" }));
      setCalibMsg(err.detail || "Failed to pin ad landmark");
      return;
    }
    const meta: ArenaProfile = await res.json();
    setPinAdLabel("");
    setNewArenaName("");
    setSelectedArenaId(meta.arena_id);
    await fetchArenas();
    setCalibMsg(
      `Pinned permanent ad to "${meta.name}" (${meta.ad_count ?? 0} ads, ${meta.view_count} views).`
    );
  };

  const handleDeleteArenaAd = async (arenaId: string, adId: string) => {
    const res = await fetch(`/api/arenas/${arenaId}/ads/${adId}`, { method: "DELETE" });
    if (res.ok) {
      await fetchArenas();
    }
  };

  const handleApplyArena = async (arenaId: string | null) => {
    if (!activeClipId) return;
    setApplyingArena(true);
    setCalibMsg(
      arenaId
        ? `Running Arena Visual Memory v2 (GPU XFeat + Pinned Ads) "${arenaId}" across clip...`
        : "Reverting to automatic keypoint calibration..."
    );
    try {
      const res = await fetch(`/api/clips/${activeClipId}/apply-arena`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ arena_id: arenaId, stride: 12 }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Arena localization failed" }));
        setCalibMsg(err.detail || "Arena localization failed");
        return;
      }
      const updated: TracksPayload = await res.json();
      setData(updated);
      setCalibMsg(
        arenaId
          ? `Arena "${arenaId}" localized ${updated.summary.coverage_pct}% of clip (${updated.summary.median_reproj_err_px ?? "—"}px err · ${updated.summary.stabilized_jitter_cm ?? "—"}cm jitter)!`
          : "Reverted to automatic SHL keypoint calibration."
      );
      fetchClips(activeClipId);
    } finally {
      setApplyingArena(false);
    }
  };

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/upload", { method: "POST", body: fd });
    if (res.ok) {
      const info = await res.json();
      setUploadJob({
        job_id: info.job_id,
        clip_id: info.clip_id,
        status: "running",
        stage: "uploading",
        progress: 2,
        detail: `Processing ${file.name} on GPU...`,
      });
    }
    e.target.value = "";
  };

  const teamColors: Record<TeamKey, string> = useMemo(
    () => ({
      home: overrides.team_colors.home || data?.teams.home.color || "#ef4444",
      away: overrides.team_colors.away || data?.teams.away.color || "#f8fafc",
      referee: data?.teams.referee.color || "#facc15",
      unknown: "#94a3b8",
    }),
    [data, overrides]
  );

  const homeName = overrides.team_names.home || data?.teams.home.name || "Home";
  const awayName = overrides.team_names.away || data?.teams.away.name || "Away";

  const currentFrame = data?.frames[currentFrameIdx] ?? null;
  const selectedPlayer = useMemo(() => {
    if (selectedTrackId === null || !currentFrame) return null;
    return currentFrame.players.find((p) => p.id === selectedTrackId) ?? null;
  }, [selectedTrackId, currentFrame]);

  interface PlayerSpeedEntry {
    trackId: number;
    team: TeamKey;
    jersey: string;
    peakSpeed: number;
    peakFrame: number;
    avgSpeed: number;
    frameCount: number;
  }

  const playerSpeedStats = useMemo<PlayerSpeedEntry[]>(() => {
    if (!data) return [];
    const byId = new Map<
      number,
      { team: TeamKey; peakSpeed: number; peakFrame: number; sumSpeed: number; frameCount: number }
    >();
    for (const f of data.frames) {
      if (!f.valid) continue;
      for (const p of f.players) {
        if (p.role !== "player") continue;
        const team = overrides.team_overrides[String(p.id)] ?? p.team;
        const cur = byId.get(p.id);
        if (!cur) {
          byId.set(p.id, {
            team,
            peakSpeed: p.speed_kmh,
            peakFrame: f.frame,
            sumSpeed: p.speed_kmh,
            frameCount: 1,
          });
        } else {
          cur.team = team;
          cur.sumSpeed += p.speed_kmh;
          cur.frameCount += 1;
          if (p.speed_kmh > cur.peakSpeed) {
            cur.peakSpeed = p.speed_kmh;
            cur.peakFrame = f.frame;
          }
        }
      }
    }
    const list: PlayerSpeedEntry[] = [];
    for (const [trackId, st] of byId.entries()) {
      list.push({
        trackId,
        team: st.team,
        jersey: overrides.jersey_numbers[String(trackId)] ?? "",
        peakSpeed: Math.round(st.peakSpeed * 10) / 10,
        peakFrame: st.peakFrame,
        avgSpeed: Math.round((st.sumSpeed / Math.max(1, st.frameCount)) * 10) / 10,
        frameCount: st.frameCount,
      });
    }
    list.sort((a, b) => b.peakSpeed - a.peakSpeed);
    return list;
  }, [data, overrides]);

  const peakHomeEntry = useMemo(
    () => playerSpeedStats.find((s) => s.team === "home") ?? null,
    [playerSpeedStats]
  );
  const peakAwayEntry = useMemo(
    () => playerSpeedStats.find((s) => s.team === "away") ?? null,
    [playerSpeedStats]
  );

  const filteredSpeedStats = useMemo(() => {
    return playerSpeedStats.filter((s) => {
      if (speedTeamFilter !== "all" && s.team !== speedTeamFilter) return false;
      if (minSpeedFilter > 0 && s.peakSpeed < minSpeedFilter) return false;
      return true;
    });
  }, [playerSpeedStats, speedTeamFilter, minSpeedFilter]);

  const isolatedTrackIds = useMemo(() => {
    if (!isolateSpeedFiltered) return null;
    return new Set(filteredSpeedStats.map((s) => s.trackId));
  }, [isolateSpeedFiltered, filteredSpeedStats]);

  const jumpToPlayerPeak = useCallback(
    (trackId: number, frameIdx: number) => {
      videoRef.current?.pause();
      setIsPlaying(false);
      seekToFrame(frameIdx);
      setSelectedTrackId(trackId);
      setShowBoxes(true);
      setShowSpeeds(true);
    },
    [seekToFrame]
  );

  const videoUrl = activeClipId ? `/api/clips/${activeClipId}/video/source` : "";

  const frameHealthStatus = currentFrame?.health?.status ?? (currentFrame?.valid ? "good" : "bad");
  const frameHealthLabel = useMemo(() => {
    if (!currentFrame) return "";
    if (currentFrame.manual_anchor) return "Manual Anchor (Pinned)";
    if (!currentFrame.valid) return "Uncalibrated / Non-Main Cam";
    const h = currentFrame.health;
    if (!h) return currentFrame.interpolated_h ? "Ad-Locked" : "Calibrated";
    const reasonStr = h.reasons.length > 0 ? ` · ${h.reasons[0]}` : "";
    return `Health ${h.score}%${reasonStr}`;
  }, [currentFrame]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-badge">HA</div>
          <div>
            <h1>HockeyAnalyzer</h1>
            <span>Static-Ad Camera Lock · Physics Health Monitor · Instant Anchor Calibration</span>
          </div>
        </div>

        <div className="topbar-controls">
          <select
            className="select-input"
            value={activeClipId}
            onFocus={() => fetchClips()}
            onChange={(e) => setActiveClipId(e.target.value)}
          >
            {clips.length === 0 && <option value="">No processed clips yet</option>}
            {clips.map((c) => (
              <option key={c.clip_id} value={c.clip_id}>
                {c.clip_id} ({c.duration_s}s · {c.summary.coverage_pct ?? 0}% cov)
              </option>
            ))}
          </select>

          <input
            ref={fileInputRef}
            type="file"
            accept="video/*"
            style={{ display: "none" }}
            onChange={handleUpload}
          />
          <button
            className="btn btn-primary"
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload size={14} /> Process New Clip
          </button>
        </div>
      </header>

      {uploadJob && (
        <div className="progress-banner">
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13 }}>
            <strong>
              {uploadJob.status === "error"
                ? `Error: ${uploadJob.error}`
                : uploadJob.status === "done"
                ? `Finished processing ${uploadJob.clip_id}`
                : `${uploadJob.stage.toUpperCase()} — ${uploadJob.detail}`}
            </strong>
            <span className="mono">{Math.round(uploadJob.progress)}%</span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${uploadJob.progress}%` }} />
          </div>
        </div>
      )}

      {calibrating && data && (
        <div className="calib-banner">
          <div className="calib-banner-left" style={{ flexWrap: "wrap" }}>
            <Crosshair size={16} color="#38bdf8" />
            <div className="btn-group">
              <button
                className={`btn btn-sm ${calibSubMode === "point" ? "active" : ""}`}
                onClick={() => {
                  setCalibSubMode("point");
                  setPendingVideoPt(null);
                }}
              >
                Pins ({draftPoints.length})
              </button>
              <button
                className={`btn btn-sm ${calibSubMode === "line" ? "active" : ""}`}
                onClick={() => {
                  setCalibSubMode("line");
                  setPendingVideoPt(null);
                }}
              >
                Draw Lines ({draftLines.length})
              </button>
              {calibSubMode === "line" && (
                <select
                  className="select-input"
                  style={{ minWidth: 155, padding: "4px 8px", fontSize: 12 }}
                  value={activeLineId}
                  onChange={(e) => setActiveLineId(e.target.value)}
                >
                  {RINK_LINE_OPTIONS.map((opt) => (
                    <option key={opt.id} value={opt.id}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              )}
            </div>

            <span style={{ color: "#cbd5e1", fontSize: 12 }}>
              {calibSubMode === "line"
                ? "Drag along the selected ice line on the video (drag endpoints anytime to refine)."
                : pendingVideoPt
                ? `Click the matching landmark on the 2D RINK for Pin #${draftPoints.length + 1}`
                : "Click video → click 2D rink. Drag any pin on either side to adjust live · Right-click to delete."}
            </span>

            {previewErr !== null && (
              <span className="pill ok">Live Preview: {previewErr}px err</span>
            )}
            {previewTripod && (
              <span className="pill">
                3D Cam: X={previewTripod.x_m}m · +{(previewTripod.y_m - 30).toFixed(1)}m back · Z={previewTripod.z_m}m
              </span>
            )}
          </div>

          <div className="btn-group">
            <button
              className="btn btn-sm"
              onClick={() => {
                if (pendingVideoPt) setPendingVideoPt(null);
                else if (calibSubMode === "line" && draftLines.length > 0)
                  setDraftLines((lns) => lns.slice(0, -1));
                else setDraftPoints((pts) => pts.slice(0, -1));
              }}
              disabled={!pendingVideoPt && draftPoints.length === 0 && draftLines.length === 0}
            >
              <RotateCcw size={13} /> Undo
            </button>
            <button
              className="btn btn-primary btn-sm"
              disabled={draftPoints.length + draftLines.length < 4 || savingAnchor}
              onClick={handleApplyAnchor}
            >
              <Check size={13} /> {savingAnchor ? "Solving..." : "Lock Anchor & Re-Track Shot"}
            </button>
            <button
              className="btn btn-sm"
              onClick={() => {
                setCalibrating(false);
                setPendingVideoPt(null);
                setDraftPoints([]);
                setDraftLines([]);
                setPreviewH(null);
              }}
            >
              <X size={13} /> Cancel
            </button>
          </div>
        </div>
      )}

      {calibMsg && (
        <div
          className="info-banner"
          style={
            calibrating
              ? {
                  background: "rgba(239, 68, 68, 0.14)",
                  borderColor: "rgba(239, 68, 68, 0.45)",
                  color: "#fecaca",
                }
              : undefined
          }
        >
          <span>{calibMsg}</span>
          <button className="btn btn-sm" onClick={() => setCalibMsg(null)}>
            <X size={12} />
          </button>
        </div>
      )}

      {!data ? (
        <div className="empty-state">
          <p style={{ fontSize: 16, marginBottom: 8 }}>No tracked clip loaded.</p>
          <p>Click <strong>Process New Clip</strong> above or run the CLI pipeline on an .mp4 file.</p>
        </div>
      ) : (
        <>
          <main className="main-grid">
            {/* LEFT: Broadcast Video + Live 60fps Canvas Overlay + Health Bar */}
            <section className="card">
              <div className="card-header">
                <div className="card-title">
                  <span>Broadcast Video</span>
                  {currentFrame && (
                    <span
                      className={`pill ${
                        currentFrame.manual_anchor
                          ? ""
                          : frameHealthStatus === "good"
                          ? "ok"
                          : frameHealthStatus === "warn"
                          ? "warn"
                          : "bad"
                      }`}
                    >
                      {frameHealthLabel}
                    </span>
                  )}
                </div>

                <div className="btn-group">
                  <button
                    className={`btn btn-sm ${showIceGrid ? "active" : ""}`}
                    onClick={() => setShowIceGrid((v) => !v)}
                    title="Live projected IIHF rink lines on video"
                  >
                    <Grid size={13} /> Ice Grid
                  </button>
                  <button
                    className={`btn btn-sm ${showBoxes ? "active" : ""}`}
                    onClick={() => setShowBoxes((v) => !v)}
                    title="Show tracked player boxes on video"
                  >
                    <Square size={13} /> Boxes
                  </button>
                  <button
                    className={`btn btn-sm ${calibrating ? "btn-primary" : ""}`}
                    disabled={!data.has_cache}
                    title={
                      data.has_cache
                        ? "Pin 4+ exact landmarks on this frame and re-track the shot in <1s"
                        : "Re-process clip once to enable instant anchor calibration"
                    }
                    onClick={startCalibrating}
                  >
                    <Crosshair size={13} /> Calibrate Frame
                  </button>
                </div>
              </div>

              <div className="video-stage">
                <video
                  ref={videoRef}
                  src={videoUrl}
                  playsInline
                  onPlay={() => setIsPlaying(true)}
                  onPause={() => setIsPlaying(false)}
                  onEnded={() => setIsPlaying(false)}
                />
                <VideoOverlayCanvas
                  videoWidth={data.width}
                  videoHeight={data.height}
                  rink={data.rink}
                  frame={currentFrame}
                  overrideH={previewH}
                  showIceGrid={showIceGrid}
                  showBoxes={showBoxes}
                  showPuck={showPuck}
                  showSpeeds={showSpeeds}
                  selectedTrackId={selectedTrackId}
                  highlightedTrackIds={isolatedTrackIds}
                  teamColors={teamColors}
                  overrides={overrides}
                  calibrating={calibrating}
                  calibSubMode={calibSubMode}
                  activeLineId={activeLineId}
                  pendingVideoPt={pendingVideoPt}
                  draftPoints={draftPoints}
                  draftLines={draftLines}
                  perPointErrs={previewPointErrs}
                  onClickVideo={(imgX, imgY) => setPendingVideoPt({ x: imgX, y: imgY })}
                  onMovePointVideo={(idx, imgX, imgY) =>
                    setDraftPoints((prev) =>
                      prev.map((p, i) => (i === idx ? { ...p, img_x: imgX, img_y: imgY } : p))
                    )
                  }
                  onDeletePoint={(idx) =>
                    setDraftPoints((prev) => prev.filter((_, i) => i !== idx))
                  }
                  onAddLine={(ln) => setDraftLines((prev) => [...prev, ln])}
                  onMoveLineEndpoint={(idx, end, imgX, imgY) =>
                    setDraftLines((prev) =>
                      prev.map((l, i) =>
                        i === idx
                          ? end === 1
                            ? { ...l, img_x1: imgX, img_y1: imgY }
                            : { ...l, img_x2: imgX, img_y2: imgY }
                          : l
                      )
                    )
                  }
                  pinningAd={pinningAd}
                  onPinAdBox={handlePinAdBox}
                />
              </div>

              <div className="transport">
                <div className="timeline-row">
                  <span className="mono">{(currentFrameIdx / data.fps).toFixed(2)}s</span>
                  <input
                    className="timeline-slider"
                    type="range"
                    min={0}
                    max={Math.max(0, data.frames.length - 1)}
                    value={currentFrameIdx}
                    onChange={(e) => seekToFrame(Number(e.target.value))}
                  />
                  <span className="mono">
                    F{currentFrameIdx}/{data.total_frames - 1}
                  </span>
                </div>

                {/* Color-coded Physics Calibration Health Strip */}
                <HealthTimelineBar
                  frames={data.frames}
                  currentFrameIdx={currentFrameIdx}
                  onSeek={seekToFrame}
                />

                <div className="transport-buttons">
                  <div className="btn-group">
                    <button
                      className="btn btn-sm"
                      onClick={() => seekToFrame(currentFrameIdx - 1)}
                      title="Previous frame (←)"
                    >
                      <SkipBack size={14} />
                    </button>
                    <button
                      className="btn btn-primary btn-sm"
                      onClick={togglePlay}
                      title="Play / Pause (Space)"
                    >
                      {isPlaying ? <Pause size={14} /> : <Play size={14} />}
                      {isPlaying ? "Pause" : "Play"}
                    </button>
                    <button
                      className="btn btn-sm"
                      onClick={() => seekToFrame(currentFrameIdx + 1)}
                      title="Next frame (→)"
                    >
                      <SkipForward size={14} />
                    </button>
                    <button
                      className="btn btn-sm"
                      onClick={jumpToNextIssue}
                      title="Jump to next physics anomaly or uncalibrated frame"
                    >
                      <AlertTriangle size={13} color="#f59e0b" /> Next Issue
                    </button>
                  </div>

                  <div className="btn-group">
                    {[0.25, 0.5, 1].map((rate) => (
                      <button
                        key={rate}
                        className={`btn btn-sm ${playbackRate === rate ? "active" : ""}`}
                        onClick={() => {
                          setPlaybackRate(rate);
                          if (videoRef.current) videoRef.current.playbackRate = rate;
                        }}
                      >
                        {rate}×
                      </button>
                    ))}
                  </div>
                </div>

                {/* Arena Visual Memory Bar: calibrate 2-3 views ONCE per arena -> 0 clicks per full 60-min game! */}
                <div className="arena-bar">
                  <div className="btn-group">
                    <MapPin size={14} color="#38bdf8" />
                    <strong style={{ fontSize: 12 }}>Arena Memory</strong>
                    <select
                      className="select-input"
                      style={{ minWidth: 185, padding: "4px 8px", fontSize: 12 }}
                      value={selectedArenaId}
                      onFocus={() => fetchArenas()}
                      onChange={(e) => setSelectedArenaId(e.target.value)}
                    >
                      {arenas.length === 0 && <option value="">No saved arenas yet</option>}
                      {arenas.map((a) => (
                        <option key={a.arena_id} value={a.arena_id}>
                          {a.name} ({a.view_count} {a.view_count === 1 ? "view" : "views"}
                          {(a.ad_count ?? 0) > 0 ? ` · ${a.ad_count} ads` : ""})
                        </option>
                      ))}
                    </select>
                    <button
                      className="btn btn-primary btn-sm"
                      disabled={!selectedArenaId || !data.has_cache || applyingArena}
                      onClick={() => handleApplyArena(selectedArenaId)}
                      title="Auto-localize the ENTIRE clip/game against this arena's static ad/board memory (0.5px accuracy)"
                    >
                      {applyingArena ? "Localizing..." : "Apply Arena"}
                    </button>
                    {data.arena_id && (
                      <button
                        className="btn btn-sm"
                        disabled={applyingArena}
                        onClick={() => handleApplyArena(null)}
                        title="Clear Arena Memory and revert to auto keypoints"
                      >
                        Reset Auto
                      </button>
                    )}
                  </div>

                  <div className="btn-group">
                    <input
                      type="text"
                      placeholder="New arena name (optional)"
                      value={newArenaName}
                      onChange={(e) => setNewArenaName(e.target.value)}
                      style={{
                        width: 165,
                        padding: "4px 8px",
                        borderRadius: 6,
                        border: "1px solid var(--border)",
                        background: "var(--panel)",
                        fontSize: 12,
                      }}
                    />
                    <button
                      className="btn btn-sm"
                      disabled={!currentFrame?.valid}
                      onClick={handleSaveFrameToArena}
                      title="Add this calibrated frame's static ads/boards to the Arena Profile (save 2-3 views: Left, Center, Right once per season!)"
                    >
                      <BookmarkPlus size={13} /> Save Frame to Arena
                    </button>
                    <button
                      className={`btn btn-sm ${pinningAd ? "btn-primary" : ""}`}
                      disabled={!currentFrame?.valid || calibrating}
                      onClick={() => {
                        setPinningAd((v) => !v);
                        if (!pinningAd) {
                          setCalibMsg(
                            "Drag a box on the video over a permanent wall/board sign (e.g. JULIUS, DOMOLIFT, alperia) to pin it to this Arena."
                          );
                        }
                      }}
                      title="Box a permanent stadium ad sign (e.g. JULIUS) on this calibrated frame so future games lock onto it across zooms & seasons"
                    >
                      <Square size={13} /> {pinningAd ? "Cancel Pin Ad" : "Pin Ad"}
                    </button>
                    {pinningAd && (
                      <input
                        type="text"
                        placeholder="Ad label (e.g. JULIUS)"
                        value={pinAdLabel}
                        onChange={(e) => setPinAdLabel(e.target.value)}
                        style={{
                          width: 135,
                          padding: "4px 8px",
                          borderRadius: 6,
                          border: "1px solid #34d399",
                          background: "var(--panel)",
                          fontSize: 12,
                        }}
                      />
                    )}
                  </div>
                </div>

                {/* Pinned Permanent Ad Chips for Selected Arena */}
                {(() => {
                  const selArena = arenas.find((a) => a.arena_id === selectedArenaId);
                  if (!selArena?.ads || selArena.ads.length === 0) return null;
                  return (
                    <div className="anchor-chips-row">
                      <span className="mono" style={{ fontSize: 11 }}>
                        Pinned Ads ({selArena.name}):
                      </span>
                      {selArena.ads.map((ad) => (
                        <span key={ad.ad_id} className="anchor-chip">
                          <span className="anchor-chip-jump" style={{ cursor: "default" }}>
                            {ad.label}
                          </span>
                          <button
                            className="anchor-chip-del"
                            onClick={() => handleDeleteArenaAd(selArena.arena_id, ad.ad_id)}
                            title="Remove pinned ad"
                          >
                            ×
                          </button>
                        </span>
                      ))}
                    </div>
                  );
                })()}

                {/* Saved Manual Anchors Chips */}
                {data.anchors && data.anchors.length > 0 && (
                  <div className="anchor-chips-row">
                    <span className="mono" style={{ fontSize: 11 }}>
                      Manual Anchors:
                    </span>
                    {data.anchors.map((a) => (
                      <span key={a.frame} className="anchor-chip">
                        <button
                          className="anchor-chip-jump"
                          onClick={() => seekToFrame(a.frame)}
                        >
                          F{a.frame} ({a.points.length} pts)
                        </button>
                        <button
                          className="anchor-chip-del"
                          onClick={() => handleDeleteAnchor(a.frame)}
                          title="Delete anchor & re-solve"
                        >
                          ×
                        </button>
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </section>

            {/* RIGHT: 2D IIHF Tactical Rink + Telestration */}
            <section className="card">
              <div className="card-header">
                <div className="card-title">
                  <span>2D Tactical Rink ({data.rink.standard})</span>
                  {calibrating && (
                    <span className="pill">
                      {pendingVideoPt ? "Click Matching Rink Landmark" : "Click Video First"}
                    </span>
                  )}
                </div>

                <div className="btn-group">
                  <label className="team-chip">
                    <input
                      type="color"
                      value={teamColors.home}
                      onChange={(e) =>
                        persistOverrides({
                          ...overrides,
                          team_colors: { ...overrides.team_colors, home: e.target.value },
                        })
                      }
                    />
                    <input
                      type="text"
                      value={homeName}
                      onChange={(e) =>
                        persistOverrides({
                          ...overrides,
                          team_names: { ...overrides.team_names, home: e.target.value },
                        })
                      }
                    />
                  </label>
                  <label className="team-chip">
                    <input
                      type="color"
                      value={teamColors.away}
                      onChange={(e) =>
                        persistOverrides({
                          ...overrides,
                          team_colors: { ...overrides.team_colors, away: e.target.value },
                        })
                      }
                    />
                    <input
                      type="text"
                      value={awayName}
                      onChange={(e) =>
                        persistOverrides({
                          ...overrides,
                          team_names: { ...overrides.team_names, away: e.target.value },
                        })
                      }
                    />
                  </label>
                </div>
              </div>

              <div className="rink-stage">
                <RinkCanvas
                  rink={data.rink}
                  videoWidth={data.width}
                  videoHeight={data.height}
                  frames={data.frames}
                  currentFrameIdx={currentFrameIdx}
                  fps={data.fps}
                  teamColors={teamColors}
                  overrides={overrides}
                  selectedTrackId={selectedTrackId}
                  onSelectTrack={setSelectedTrackId}
                  showTrails={showTrails}
                  showSpeeds={showSpeeds}
                  showHeatmap={showHeatmap}
                  showRefs={showRefs}
                  showPuck={showPuck}
                  showCameraFov={showCameraFov}
                  highlightedTrackIds={isolatedTrackIds}
                  overrideH={previewH}
                  drawTool={drawTool}
                  drawColor={drawColor}
                  shapes={shapes}
                  onAddShape={(sh) => setShapes((prev) => [...prev, sh])}
                  calibrating={calibrating}
                  awaitingRinkClick={Boolean(pendingVideoPt)}
                  activeLineId={calibrating && calibSubMode === "line" ? activeLineId : null}
                  draftPoints={draftPoints}
                  onClickRinkLandmark={(rinkX, rinkY, label) => {
                    if (!pendingVideoPt) return;
                    setDraftPoints((prev) => [
                      ...prev,
                      {
                        img_x: pendingVideoPt.x,
                        img_y: pendingVideoPt.y,
                        rink_x: rinkX,
                        rink_y: rinkY,
                        label,
                      },
                    ]);
                    setPendingVideoPt(null);
                  }}
                  onMovePointRink={(idx, rinkX, rinkY, label) =>
                    setDraftPoints((prev) =>
                      prev.map((p, i) =>
                        i === idx ? { ...p, rink_x: rinkX, rink_y: rinkY, label } : p
                      )
                    )
                  }
                />

                <div className="toolbar-row">
                  <div className="btn-group">
                    <button
                      className={`btn btn-sm ${drawTool === "select" ? "active" : ""}`}
                      onClick={() => setDrawTool("select")}
                    >
                      <MousePointer2 size={13} /> Select
                    </button>
                    <button
                      className={`btn btn-sm ${drawTool === "arrow" ? "active" : ""}`}
                      onClick={() => setDrawTool("arrow")}
                    >
                      <ArrowRight size={13} /> Arrow
                    </button>
                    <button
                      className={`btn btn-sm ${drawTool === "freehand" ? "active" : ""}`}
                      onClick={() => setDrawTool("freehand")}
                    >
                      <Pencil size={13} /> Draw
                    </button>
                    <button
                      className={`btn btn-sm ${drawTool === "circle" ? "active" : ""}`}
                      onClick={() => setDrawTool("circle")}
                    >
                      <Circle size={13} /> Zone
                    </button>
                    <div style={{ display: "flex", gap: 5, marginLeft: 4 }}>
                      {DRAW_COLORS.map((c) => (
                        <button
                          key={c}
                          className={`swatch ${drawColor === c ? "selected" : ""}`}
                          style={{ background: c }}
                          onClick={() => setDrawColor(c)}
                        />
                      ))}
                    </div>
                    <button
                      className="btn btn-sm"
                      onClick={() => setShapes((s) => s.slice(0, -1))}
                      disabled={shapes.length === 0}
                    >
                      <RotateCcw size={13} />
                    </button>
                    <button
                      className="btn btn-sm"
                      onClick={() => setShapes([])}
                      disabled={shapes.length === 0}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>

                  <div className="btn-group">
                    <button
                      className={`btn btn-sm ${showCameraFov ? "active" : ""}`}
                      onClick={() => setShowCameraFov((v) => !v)}
                      title="Highlight the exact visible ice area seen by the camera"
                    >
                      Cam FOV
                    </button>
                    <button
                      className={`btn btn-sm ${showTrails ? "active" : ""}`}
                      onClick={() => setShowTrails((v) => !v)}
                    >
                      Trails
                    </button>
                    <button
                      className={`btn btn-sm ${showSpeeds ? "active" : ""}`}
                      onClick={() => setShowSpeeds((v) => !v)}
                    >
                      <Gauge size={13} /> km/h
                    </button>
                    <button
                      className={`btn btn-sm ${showHeatmap ? "active" : ""}`}
                      onClick={() => setShowHeatmap((v) => !v)}
                    >
                      <Flame size={13} /> Heatmap
                    </button>
                    <button
                      className={`btn btn-sm ${showRefs ? "active" : ""}`}
                      onClick={() => setShowRefs((v) => !v)}
                    >
                      Refs
                    </button>
                    <button
                      className={`btn btn-sm ${showPuck ? "active" : ""}`}
                      onClick={() => setShowPuck((v) => !v)}
                      title="Show experimental single-frame puck detections"
                    >
                      Puck
                    </button>
                  </div>
                </div>

                {selectedTrackId !== null && !calibrating && (
                  <div className="inspector-bar">
                    <div>
                      <strong>Track #{selectedTrackId}</strong>
                      {selectedPlayer && (
                        <span className="mono" style={{ marginLeft: 10 }}>
                          {selectedPlayer.role} · ({selectedPlayer.x}m, {selectedPlayer.y}m) ·{" "}
                          {selectedPlayer.speed_kmh} km/h
                        </span>
                      )}
                    </div>
                    <div className="btn-group">
                      <input
                        type="text"
                        placeholder="Jersey #"
                        value={overrides.jersey_numbers[String(selectedTrackId)] ?? ""}
                        onChange={(e) =>
                          persistOverrides({
                            ...overrides,
                            jersey_numbers: {
                              ...overrides.jersey_numbers,
                              [String(selectedTrackId)]: e.target.value.slice(0, 3),
                            },
                          })
                        }
                        style={{
                          width: 72,
                          padding: "4px 8px",
                          borderRadius: 6,
                          border: "1px solid var(--border)",
                          background: "var(--panel)",
                          fontSize: 12,
                        }}
                      />
                      {(["home", "away", "referee"] as TeamKey[]).map((t) => (
                        <button
                          key={t}
                          className={`btn btn-sm ${
                            (overrides.team_overrides[String(selectedTrackId)] ??
                              selectedPlayer?.team) === t
                              ? "active"
                              : ""
                          }`}
                          onClick={() =>
                            persistOverrides({
                              ...overrides,
                              team_overrides: {
                                ...overrides.team_overrides,
                                [String(selectedTrackId)]: t,
                              },
                            })
                          }
                        >
                          {t === "home" ? homeName : t === "away" ? awayName : "Ref"}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </section>
          </main>

          {/* Summary Analytics Strip */}
          <section className="stats-strip">
            <div className="stat-card">
              <div className="stat-label">Physics Health (G / W / B)</div>
              <div className="stat-value">
                {data.summary.health
                  ? `${data.summary.health.good_pct}% / ${data.summary.health.warn_pct}% / ${data.summary.health.bad_pct}%`
                  : `${data.summary.coverage_pct}%`}
              </div>
              <div className="stat-sub">
                {data.summary.health
                  ? `${data.summary.health.physics_anomaly_frames} anomaly frames · ${data.summary.manual_anchor_count ?? 0} anchors`
                  : `${data.summary.valid_frames}/${data.total_frames} frames`}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Camera Stabilization</div>
              <div className="stat-value">
                {data.summary.stabilized_jitter_cm !== undefined
                  ? `${data.summary.stabilized_jitter_cm} cm`
                  : `${data.summary.median_reproj_err_px ?? "—"} px`}
              </div>
              <div className="stat-sub">
                {data.summary.raw_jitter_cm !== undefined
                  ? `Down from ${data.summary.raw_jitter_cm} cm raw wobble`
                  : "Median reprojection error"}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Zone Occupancy (L / N / R)</div>
              <div className="stat-value">
                {data.summary.zone_pct.left}% / {data.summary.zone_pct.neutral}% /{" "}
                {data.summary.zone_pct.right}%
              </div>
              <div className="stat-sub">Based on active skater centroid</div>
            </div>
            <div className="stat-card">
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 6,
                  marginBottom: 4,
                }}
              >
                <div className="stat-label" style={{ marginBottom: 0 }}>
                  Peak Skater Speed
                </div>
                <button
                  className={`btn btn-sm ${showSpeedFilter ? "active" : ""}`}
                  style={{ padding: "2px 7px", fontSize: 11 }}
                  onClick={() => setShowSpeedFilter((v) => !v)}
                  title="Filter and inspect which player reached each peak speed"
                >
                  <Filter size={11} /> Filter
                </button>
              </div>
              <div className="stat-value" style={{ display: "flex", alignItems: "baseline", gap: 6, flexWrap: "wrap" }}>
                <button
                  className="speed-jump-link"
                  disabled={!peakHomeEntry}
                  onClick={() =>
                    peakHomeEntry && jumpToPlayerPeak(peakHomeEntry.trackId, peakHomeEntry.peakFrame)
                  }
                  title={
                    peakHomeEntry
                      ? `Jump to ${homeName} #${peakHomeEntry.jersey || peakHomeEntry.trackId} at F${peakHomeEntry.peakFrame}`
                      : ""
                  }
                  style={{
                    color:
                      (peakHomeEntry?.peakSpeed ?? data.summary.max_speed_home_kmh) >= 40
                        ? "#fb923c"
                        : "inherit",
                  }}
                >
                  {peakHomeEntry ? peakHomeEntry.peakSpeed : data.summary.max_speed_home_kmh}
                </button>
                <span style={{ color: "var(--muted)", fontWeight: 400 }}>/</span>
                <button
                  className="speed-jump-link"
                  disabled={!peakAwayEntry}
                  onClick={() =>
                    peakAwayEntry && jumpToPlayerPeak(peakAwayEntry.trackId, peakAwayEntry.peakFrame)
                  }
                  title={
                    peakAwayEntry
                      ? `Jump to ${awayName} #${peakAwayEntry.jersey || peakAwayEntry.trackId} at F${peakAwayEntry.peakFrame}`
                      : ""
                  }
                  style={{
                    color:
                      (peakAwayEntry?.peakSpeed ?? data.summary.max_speed_away_kmh) >= 40
                        ? "#fb923c"
                        : "inherit",
                  }}
                >
                  {peakAwayEntry ? peakAwayEntry.peakSpeed : data.summary.max_speed_away_kmh}
                </button>
                <span style={{ fontSize: 13, fontWeight: 600, color: "var(--muted)" }}>km/h</span>
              </div>
              <div className="stat-sub" style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                {peakHomeEntry && (
                  <span
                    className="mono"
                    style={{ fontSize: 11, cursor: "pointer" }}
                    onClick={() => jumpToPlayerPeak(peakHomeEntry.trackId, peakHomeEntry.peakFrame)}
                  >
                    {homeName}: {peakHomeEntry.jersey ? `#${peakHomeEntry.jersey}` : `ID ${peakHomeEntry.trackId}`} (F
                    {peakHomeEntry.peakFrame})
                  </span>
                )}
                {peakAwayEntry && (
                  <span
                    className="mono"
                    style={{ fontSize: 11, cursor: "pointer" }}
                    onClick={() => jumpToPlayerPeak(peakAwayEntry.trackId, peakAwayEntry.peakFrame)}
                  >
                    · {awayName}: {peakAwayEntry.jersey ? `#${peakAwayEntry.jersey}` : `ID ${peakAwayEntry.trackId}`} (F
                    {peakAwayEntry.peakFrame})
                  </span>
                )}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Puck Coverage</div>
              <div className="stat-value">{data.summary.puck_coverage_pct}%</div>
              <div className="stat-sub">
                {data.summary.puck_frames} frames · {data.summary.unique_tracks} tracks
              </div>
            </div>
          </section>

          {showSpeedFilter && (
            <section className="speed-filter-panel">
              <div className="speed-filter-header">
                <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                  <strong>Skater Peak Speed Breakdown ({filteredSpeedStats.length} players)</strong>
                  <div className="btn-group">
                    {(["all", "home", "away"] as const).map((tm) => (
                      <button
                        key={tm}
                        className={`btn btn-sm ${speedTeamFilter === tm ? "active" : ""}`}
                        onClick={() => setSpeedTeamFilter(tm)}
                      >
                        {tm === "all" ? "All Teams" : tm === "home" ? homeName : awayName}
                      </button>
                    ))}
                  </div>
                  <div className="btn-group">
                    {[0, 25, 30, 35, 40].map((thr) => (
                      <button
                        key={thr}
                        className={`btn btn-sm ${minSpeedFilter === thr ? "active" : ""}`}
                        onClick={() => setMinSpeedFilter(thr)}
                      >
                        {thr === 0 ? "All Speeds" : `≥ ${thr} km/h`}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="btn-group">
                  <button
                    className={`btn btn-sm ${isolateSpeedFiltered ? "active" : ""}`}
                    onClick={() => setIsolateSpeedFiltered((v) => !v)}
                    title="Dim non-matching skaters on both the video and 2D rink"
                  >
                    <Eye size={13} /> Isolate Matching on Video & Rink
                  </button>
                  {selectedTrackId !== null && (
                    <button className="btn btn-sm" onClick={() => setSelectedTrackId(null)}>
                      Clear Selection
                    </button>
                  )}
                  <button className="btn btn-sm" onClick={() => setShowSpeedFilter(false)}>
                    <X size={13} />
                  </button>
                </div>
              </div>

              {filteredSpeedStats.length === 0 ? (
                <div className="mono" style={{ padding: "8px 0" }}>
                  No skaters match ≥ {minSpeedFilter} km/h for this filter.
                </div>
              ) : (
                <div className="speed-table-wrap">
                  <table className="speed-table">
                    <thead>
                      <tr>
                        <th>Player Track</th>
                        <th>Team</th>
                        <th>Peak Speed</th>
                        <th>Peak Frame</th>
                        <th>Avg Speed</th>
                        <th>Frames</th>
                        <th></th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredSpeedStats.map((row) => {
                        const isSel = selectedTrackId === row.trackId;
                        const tCol = teamColors[row.team] || "#94a3b8";
                        const isSpike = row.peakSpeed >= 40;
                        return (
                          <tr
                            key={row.trackId}
                            className={isSel ? "selected-row" : ""}
                            onClick={() => jumpToPlayerPeak(row.trackId, row.peakFrame)}
                          >
                            <td className="mono">
                              <strong>ID {row.trackId}</strong>
                              {row.jersey && <span style={{ marginLeft: 6 }}>#{row.jersey}</span>}
                            </td>
                            <td>
                              <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                                <span
                                  style={{
                                    width: 9,
                                    height: 9,
                                    borderRadius: "50%",
                                    background: tCol,
                                    border: "1px solid rgba(255,255,255,0.3)",
                                    display: "inline-block",
                                  }}
                                />
                                {row.team === "home" ? homeName : row.team === "away" ? awayName : row.team}
                              </span>
                            </td>
                            <td className="mono">
                              <span
                                style={{
                                  fontWeight: 700,
                                  color: isSpike ? "#fb923c" : "#e2e8f0",
                                }}
                              >
                                {row.peakSpeed} km/h
                              </span>
                              {isSpike && (
                                <span className="pill warn" style={{ marginLeft: 6, padding: "1px 6px" }}>
                                  spike?
                                </span>
                              )}
                            </td>
                            <td className="mono">F{row.peakFrame}</td>
                            <td className="mono">{row.avgSpeed} km/h</td>
                            <td className="mono">{row.frameCount}</td>
                            <td style={{ textAlign: "right" }}>
                              <button
                                className={`btn btn-sm ${isSel ? "btn-primary" : ""}`}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  jumpToPlayerPeak(row.trackId, row.peakFrame);
                                }}
                              >
                                Jump to Peak
                              </button>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          )}
        </>
      )}
    </div>
  );
}

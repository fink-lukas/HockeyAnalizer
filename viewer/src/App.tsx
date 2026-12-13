import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowRight,
  Circle,
  Eye,
  Flame,
  Gauge,
  MousePointer2,
  Pause,
  Pencil,
  Play,
  RotateCcw,
  SkipBack,
  SkipForward,
  Trash2,
  Upload,
} from "lucide-react";
import { RinkCanvas } from "./components/RinkCanvas";
import {
  ClipListItem,
  ClipOverrides,
  DrawTool,
  TeamKey,
  TelestrationShape,
  TracksPayload,
} from "./types";

const DRAW_COLORS = ["#f97316", "#22c55e", "#0ea5e9", "#eab308", "#ec4899"];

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

  const [videoKind, setVideoKind] = useState<"source" | "debug">("source");
  const [currentFrameIdx, setCurrentFrameIdx] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);

  const [showTrails, setShowTrails] = useState(true);
  const [showSpeeds, setShowSpeeds] = useState(false);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [showRefs, setShowRefs] = useState(true);

  const [drawTool, setDrawTool] = useState<DrawTool>("select");
  const [drawColor, setDrawColor] = useState(DRAW_COLORS[0]);
  const [shapes, setShapes] = useState<TelestrationShape[]>([]);
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);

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

  useEffect(() => {
    fetchClips();
  }, [fetchClips]);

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
        setShapes([]);
        setIsPlaying(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeClipId]);

  // Poll active upload job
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

  // Smooth RAF video -> frame index sync
  useEffect(() => {
    let raf = 0;
    const tick = () => {
      const v = videoRef.current;
      if (v && data) {
        const idx = Math.max(
          0,
          Math.min(data.frames.length - 1, Math.round(v.currentTime * data.fps))
        );
        setCurrentFrameIdx(idx);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [data]);

  const seekToFrame = useCallback(
    (idx: number) => {
      if (!data || !videoRef.current) return;
      const clamped = Math.max(0, Math.min(data.frames.length - 1, idx));
      videoRef.current.currentTime = clamped / data.fps;
      setCurrentFrameIdx(clamped);
    },
    [data]
  );

  const togglePlay = useCallback(() => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      v.play();
      setIsPlaying(true);
    } else {
      v.pause();
      setIsPlaying(false);
    }
  }, []);

  // Keyboard shortcuts: Space = play/pause, Left/Right = step frame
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
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [togglePlay, seekToFrame, currentFrameIdx]);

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

  const videoUrl = activeClipId ? `/api/clips/${activeClipId}/video/${videoKind}` : "";

  const handleVideoSwitch = (nextKind: "source" | "debug") => {
    const t = videoRef.current?.currentTime ?? 0;
    const wasPlaying = videoRef.current ? !videoRef.current.paused : false;
    setVideoKind(nextKind);
    setTimeout(() => {
      if (videoRef.current) {
        videoRef.current.currentTime = t;
        videoRef.current.playbackRate = playbackRate;
        if (wasPlaying) videoRef.current.play();
      }
    }, 60);
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-badge">HA</div>
          <div>
            <h1>HockeyAnalyzer</h1>
            <span>Offline AI Broadcast Tracking · IIHF 60×30m Tactical Board</span>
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

      {!data ? (
        <div className="empty-state">
          <p style={{ fontSize: 16, marginBottom: 8 }}>No tracked clip loaded.</p>
          <p>Click <strong>Process New Clip</strong> above or run the CLI pipeline on an .mp4 file.</p>
        </div>
      ) : (
        <>
          <main className="main-grid">
            {/* LEFT: Broadcast Video + Transport */}
            <section className="card">
              <div className="card-header">
                <div className="card-title">
                  <span>Broadcast Video</span>
                  {currentFrame && (
                    <span
                      className={`pill ${
                        !currentFrame.valid
                          ? "bad"
                          : currentFrame.interpolated_h
                          ? "warn"
                          : "ok"
                      }`}
                    >
                      {!currentFrame.valid
                        ? "Non-Main Cam"
                        : currentFrame.interpolated_h
                        ? "Interpolated H"
                        : `Calibrated · ${currentFrame.reproj_err_px ?? "—"}px`}
                    </span>
                  )}
                </div>

                <div className="btn-group">
                  <button
                    className={`btn btn-sm ${videoKind === "source" ? "active" : ""}`}
                    onClick={() => handleVideoSwitch("source")}
                  >
                    Original
                  </button>
                  {data.debug_video_file && (
                    <button
                      className={`btn btn-sm ${videoKind === "debug" ? "active" : ""}`}
                      onClick={() => handleVideoSwitch("debug")}
                    >
                      <Eye size={13} /> Calibration QA
                    </button>
                  )}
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
              </div>

              <div className="transport">
                <div className="timeline-row">
                  <span className="mono">
                    {(currentFrameIdx / data.fps).toFixed(2)}s
                  </span>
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
              </div>
            </section>

            {/* RIGHT: 2D IIHF Tactical Rink + Telestration */}
            <section className="card">
              <div className="card-header">
                <div className="card-title">
                  <span>2D Tactical Rink ({data.rink.standard})</span>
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
                  drawTool={drawTool}
                  drawColor={drawColor}
                  shapes={shapes}
                  onAddShape={(sh) => setShapes((prev) => [...prev, sh])}
                />

                {/* Telestration & Layer Controls */}
                <div className="toolbar-row">
                  <div className="btn-group">
                    <button
                      className={`btn btn-sm ${drawTool === "select" ? "active" : ""}`}
                      onClick={() => setDrawTool("select")}
                      title="Select & edit player track"
                    >
                      <MousePointer2 size={13} /> Select
                    </button>
                    <button
                      className={`btn btn-sm ${drawTool === "arrow" ? "active" : ""}`}
                      onClick={() => setDrawTool("arrow")}
                      title="Draw tactical arrow"
                    >
                      <ArrowRight size={13} /> Arrow
                    </button>
                    <button
                      className={`btn btn-sm ${drawTool === "freehand" ? "active" : ""}`}
                      onClick={() => setDrawTool("freehand")}
                      title="Freehand route"
                    >
                      <Pencil size={13} /> Draw
                    </button>
                    <button
                      className={`btn btn-sm ${drawTool === "circle" ? "active" : ""}`}
                      onClick={() => setDrawTool("circle")}
                      title="Highlight zone"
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
                      title="Undo drawing"
                    >
                      <RotateCcw size={13} />
                    </button>
                    <button
                      className="btn btn-sm"
                      onClick={() => setShapes([])}
                      disabled={shapes.length === 0}
                      title="Clear drawings"
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>

                  <div className="btn-group">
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
                  </div>
                </div>

                {/* Human-in-the-loop Track Inspector */}
                {selectedTrackId !== null && (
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
              <div className="stat-label">Calibration Coverage</div>
              <div className="stat-value">{data.summary.coverage_pct}%</div>
              <div className="stat-sub">
                {data.summary.valid_frames}/{data.total_frames} main-cam frames ·{" "}
                {data.summary.median_reproj_err_px ?? "—"} px err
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
              <div className="stat-label">Peak Skater Speed</div>
              <div className="stat-value">
                {data.summary.max_speed_home_kmh} / {data.summary.max_speed_away_kmh} km/h
              </div>
              <div className="stat-sub">
                {homeName} vs. {awayName}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Puck Tracking Coverage</div>
              <div className="stat-value">{data.summary.puck_coverage_pct}%</div>
              <div className="stat-sub">
                {data.summary.puck_frames} frames (detected + interpolated)
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">GPU Compute Time</div>
              <div className="stat-value">{data.summary.processing_time_s}s</div>
              <div className="stat-sub">
                {data.duration_s}s clip · {data.summary.unique_tracks} tracks
              </div>
            </div>
          </section>
        </>
      )}
    </div>
  );
}

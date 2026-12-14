export type TeamKey = "home" | "away" | "referee" | "unknown";

export interface PlayerFrame {
  id: number;
  role: "player" | "goaltender" | "referee";
  team: TeamKey;
  x: number;
  y: number;
  speed_kmh: number;
  conf: number;
  bbox: [number, number, number, number];
}

export interface PuckFrame {
  x: number;
  y: number;
  conf: number;
  interpolated: boolean;
  speed_kmh: number;
  mode?: "carry" | "flight" | "goal";
  carrier_id?: number | null;
  bbox?: [number, number, number, number] | null;
}

export interface FrameHealth {
  score: number;
  status: "good" | "warn" | "bad";
  anomalies: number;
  reasons: string[];
}

export interface FrameData {
  frame: number;
  t: number;
  valid: boolean;
  segment: number;
  interpolated_h: boolean;
  manual_anchor?: boolean;
  reproj_err_px: number | null;
  H_r2i?: number[] | null; // 9 floats (3x3 row-major) mapping rink meters -> image px
  health?: FrameHealth;
  players: PlayerFrame[];
  puck: PuckFrame | null;
}

export interface RinkMeta {
  standard: string;
  length_m: number;
  width_m: number;
  corner_radius_m: number;
  goal_line_m: number;
  blue_line_m: number;
}

export interface TeamMeta {
  name: string;
  color: string;
  raw_color: string;
}

export interface HealthSummary {
  good_pct: number;
  warn_pct: number;
  bad_pct: number;
  physics_anomaly_frames: number;
  issue_count: number;
}

export interface ClipSummary {
  valid_frames: number;
  coverage_pct: number;
  median_reproj_err_px: number | null;
  raw_jitter_cm?: number;
  stabilized_jitter_cm?: number;
  puck_frames: number;
  puck_coverage_pct: number;
  unique_tracks: number;
  zone_pct: { left: number; neutral: number; right: number };
  max_speed_home_kmh: number;
  max_speed_away_kmh: number;
  processing_time_s: number;
  recalibrate_ms?: number;
  health?: HealthSummary;
  manual_anchor_count?: number;
}

export interface ClipOverrides {
  team_overrides: Record<string, TeamKey>;
  team_names: Record<string, string>;
  team_colors: Record<string, string>;
  jersey_numbers: Record<string, string>;
}

export interface AnchorPoint {
  img_x: number;
  img_y: number;
  rink_x: number;
  rink_y: number;
  label?: string;
}

export interface AnchorLine {
  line_id: string;
  img_x1: number;
  img_y1: number;
  img_x2: number;
  img_y2: number;
}

export interface SavedManualAnchor {
  frame: number;
  points: AnchorPoint[];
  lines?: AnchorLine[];
}

export interface Tripod3D {
  x_m: number;
  y_m: number;
  z_m: number;
  ptz_err_px?: number;
}

export interface ArenaAdSummary {
  ad_id: string;
  label: string;
  source_clip: string;
  frame_idx: number;
  center_rink_xy: [number, number];
}

export interface ArenaProfile {
  arena_id: string;
  name: string;
  view_count: number;
  ad_count?: number;
  tripod_3d?: Tripod3D | null;
  views: { view_id: string; source_clip: string; frame_idx: number; features: number }[];
  ads?: ArenaAdSummary[];
}

export interface TracksPayload {
  clip_id: string;
  source_name: string;
  video_file: string;
  debug_video_file: string | null;
  has_cache?: boolean;
  arena_id?: string | null;
  fps: number;
  width: number;
  height: number;
  total_frames: number;
  duration_s: number;
  rink: RinkMeta;
  teams: {
    home: TeamMeta;
    away: TeamMeta;
    referee: TeamMeta;
  };
  summary: ClipSummary;
  frames: FrameData[];
  overrides: ClipOverrides;
  anchors?: SavedManualAnchor[];
}

export interface ClipListItem {
  clip_id: string;
  source_name: string;
  duration_s: number;
  fps: number;
  summary: ClipSummary;
  has_cache?: boolean;
  has_debug: boolean;
}

export type DrawTool = "select" | "arrow" | "freehand" | "circle";

export interface TelestrationShape {
  id: string;
  tool: Exclude<DrawTool, "select">;
  color: string;
  points: { x: number; y: number }[]; // rink meters
}

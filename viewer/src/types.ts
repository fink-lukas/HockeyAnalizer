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
}

export interface FrameData {
  frame: number;
  t: number;
  valid: boolean;
  segment: number;
  interpolated_h: boolean;
  reproj_err_px: number | null;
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

export interface ClipSummary {
  valid_frames: number;
  coverage_pct: number;
  median_reproj_err_px: number | null;
  puck_frames: number;
  puck_coverage_pct: number;
  unique_tracks: number;
  zone_pct: { left: number; neutral: number; right: number };
  max_speed_home_kmh: number;
  max_speed_away_kmh: number;
  processing_time_s: number;
}

export interface ClipOverrides {
  team_overrides: Record<string, TeamKey>;
  team_names: Record<string, string>;
  team_colors: Record<string, string>;
  jersey_numbers: Record<string, string>;
}

export interface TracksPayload {
  clip_id: string;
  source_name: string;
  video_file: string;
  debug_video_file: string | null;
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
}

export interface ClipListItem {
  clip_id: string;
  source_name: string;
  duration_s: number;
  fps: number;
  summary: ClipSummary;
  has_debug: boolean;
}

export type DrawTool = "select" | "arrow" | "freehand" | "circle";

export interface TelestrationShape {
  id: string;
  tool: Exclude<DrawTool, "select">;
  color: string;
  points: { x: number; y: number }[]; // rink meters
}

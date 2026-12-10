export interface TrajectoryPoint {
  index: number;
  timestamp_s: number;
  position: [number, number, number];
  forward: [number, number, number];
  floor_y: number;
}

export interface WorldManifest {
  name: string;
  format_version: number;
  coordinate_system: string;
  num_gaussians: number;
  splat_url: string;
  splat_parts?: string[] | null;
  ply_url: string | null;
  spz_url: string | null;
  rad_url?: string | null;
  xr_splat_url?: string | null;
  xr_splat_parts?: string[] | null;
  xr_num_gaussians?: number | null;
  audio_url: string | null;
  metrics?: {
    mean_psnr_db?: number;
    mean_ssim?: number;
  } | null;
  camera_height_m: number;
  floor_y: number;
  spawn: {
    position: [number, number, number];
    look_at: [number, number, number];
  };
  bounds: {
    min: [number, number, number];
    max: [number, number, number];
  };
  trajectory: TrajectoryPoint[];
}

export interface WorldSummary {
  id: string;
  name: string;
  num_gaussians: number;
  splat_size_mb: number;
  manifest_url: string;
}

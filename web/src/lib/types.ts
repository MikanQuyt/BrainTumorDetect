type ModelLifecycleState = "loaded" | "lazy" | "fallback" | "error";

interface ModelStatus {
  preset_name: string;
  display_name: string;
  state: ModelLifecycleState;
  device: string;
  medsam_weight_source: string;
  num_classes: number;
  class_names: string[];
  prompt_mode: string;
  preprocess_mode: string;
  default_pixel_spacing_mm: [number, number] | null;
  vit_ckpt_exists: boolean;
  medsam_base_ckpt_exists: boolean;
  medsam_lora_ckpt_exists: boolean;
  is_loaded_in_memory: boolean;
  cache_size: number;
  cache_hits: number;
  cache_misses: number;
  message: string;
}

export interface DemoSample {
  id: string;
  label: string;
  filename: string;
  preset: string;
  expected_class: string;
  pixel_spacing_mm: [number, number] | null;
  image_url: string;
}

export interface PresetEntry {
  key: string;
  label: string;
  description: string;
  num_classes: number;
  class_names: string[];
  default_preprocess_mode: string;
  default_pixel_spacing_mm: [number, number] | null;
  medsam_weight_source: string;
  available: boolean;
  status: ModelStatus;
  samples: DemoSample[];
}

export interface PresetsResponse {
  ok: boolean;
  default_preset: string;
  presets: PresetEntry[];
  samples: DemoSample[];
  disclaimer: string;
}

export interface InspectResponse {
  ok: boolean;
  filename: string;
  width: number;
  height: number;
  channels: number;
  dtype: string;
  file_size_bytes: number;
  dimensions_label: string;
  warnings: string[];
  preview_png_b64: string;
}

export interface AnalyzeResponse {
  ok: boolean;
  filename: string;
  orig_shape: [number, number]; // [H, W]
  dimensions_label: string;
  has_tumor: boolean;
  early_exit: boolean;
  pred_class: number;
  pred_label: string;
  tumor_prob: number;
  confidence_prob: number;
  class_probs: Record<string, number>;
  num_classes: number;
  probability_note: string;
  mask_is_empty: boolean;
  heatmap_available: boolean;
  area_px: number;
  slice_area_pct: number;
  area_mm2: number | null;
  pixel_spacing_mm: [number, number] | null;
  is_calibrated: boolean;
  area_display_text: string;
  calibration_note: string;
  overlay_status_note: string;
  box_orig_clipped: [number, number, number, number] | null;
  preset_name: string;
  medsam_weight_source: string;
  prompt_mode_used: string | null;
  preprocess_mode_used: string;
  latency_ms: number;
  timings_ms: Record<string, number>;
  cache_hit: boolean;
  fp16_active: boolean;
  status_message: string;
  warnings: string[];
  disclaimer: string;
  model_status: ModelStatus | null;
  original_png_b64: string;
  overlay_png_b64: string | null;
  mask_png_b64: string | null;
  heatmap_png_b64: string | null;
}

export type ViewMode = "side-by-side" | "overlay" | "curtain";

export interface OverlayLayerOptions {
  maskAlpha: number;
  showMask: boolean;
  showContour: boolean;
  showBox: boolean;
  showHeatmap: boolean;
  heatmapAlpha: number;
}

export interface HistoryCase {
  id: string;
  timestamp: string;
  filename: string;
  preset_name: string;
  dimensions_label: string;
  orig_shape: [number, number];
  has_tumor: boolean;
  early_exit: boolean;
  pred_label: string;
  tumor_prob: number;
  confidence_prob: number;
  class_probs: Record<string, number>;
  area_px: number;
  slice_area_pct: number;
  area_mm2: number | null;
  pixel_spacing_mm: [number, number] | null;
  is_calibrated: boolean;
  latency_ms: number;
  cache_hit: boolean;
  medsam_weight_source: string;
  prompt_mode_used: string | null;
  box_orig_clipped: [number, number, number, number] | null;
  overlay_thumb_data_url: string;
  original_thumb_data_url: string;
}

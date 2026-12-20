import type { AnalyzeResponse, HistoryCase } from "./types";

const STORAGE_KEY = "btd_mri_studio_history_v1";
const MAX_ITEMS = 18;

async function makeThumbnail(pngB64: string | null, maxSide = 280): Promise<string> {
  if (!pngB64) return "";
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(1, maxSide / Math.max(img.width || 1, img.height || 1));
      const w = Math.max(1, Math.round(img.width * scale));
      const h = Math.max(1, Math.round(img.height * scale));
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        resolve("");
        return;
      }
      ctx.drawImage(img, 0, 0, w, h);
      resolve(canvas.toDataURL("image/jpeg", 0.82));
    };
    img.onerror = () => resolve("");
    img.src = `data:image/png;base64,${pngB64}`;
  });
}

function persistHistory(items: HistoryCase[]): void {
  if (typeof window === "undefined") return;
  if (items.length === 0) {
    window.localStorage.removeItem(STORAGE_KEY);
    return;
  }
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(items.slice(0, MAX_ITEMS)));
  } catch {
    // Gracefully shrink if quota exceeded
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(items.slice(0, 6)));
    } catch {
      // ignore storage errors
    }
  }
}

export function loadHistory(): HistoryCase[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as HistoryCase[]) : [];
  } catch {
    return [];
  }
}

export async function appendHistoryFromResult(res: AnalyzeResponse): Promise<HistoryCase> {
  const [overlayThumb, origThumb] = await Promise.all([
    makeThumbnail(res.overlay_png_b64 || res.original_png_b64),
    makeThumbnail(res.original_png_b64),
  ]);
  const entry: HistoryCase = {
    id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    timestamp: new Date().toISOString(),
    filename: res.filename,
    preset_name: res.preset_name,
    dimensions_label: res.dimensions_label,
    orig_shape: res.orig_shape,
    has_tumor: res.has_tumor,
    early_exit: res.early_exit,
    pred_label: res.pred_label,
    tumor_prob: res.tumor_prob,
    confidence_prob: res.confidence_prob,
    class_probs: res.class_probs,
    area_px: res.area_px,
    slice_area_pct: res.slice_area_pct,
    area_mm2: res.area_mm2,
    pixel_spacing_mm: res.pixel_spacing_mm,
    is_calibrated: res.is_calibrated,
    latency_ms: res.latency_ms,
    cache_hit: res.cache_hit,
    medsam_weight_source: res.medsam_weight_source,
    prompt_mode_used: res.prompt_mode_used,
    box_orig_clipped: res.box_orig_clipped,
    overlay_thumb_data_url: overlayThumb,
    original_thumb_data_url: origThumb,
  };
  const current = loadHistory();
  persistHistory([entry, ...current]);
  return entry;
}

export function removeHistoryCase(id?: string): HistoryCase[] {
  const next = id === undefined ? [] : loadHistory().filter((item) => item.id !== id);
  persistHistory(next);
  return next;
}

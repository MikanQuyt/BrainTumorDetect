import type { AnalyzeResponse } from "./types";

export type CaseExportKind = "overlay" | "mask" | "json";

function triggerDownload(url: string, filename: string, revoke = false): void {
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  if (revoke) {
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}

function safeStem(filename: string): string {
  const base = filename.replace(/\.[^/.]+$/, "");
  return base.replace(/[^a-zA-Z0-9_-]+/g, "_").slice(0, 48) || "mri_case";
}

function downloadBase64Png(pngB64: string, outFilename: string): void {
  triggerDownload(`data:image/png;base64,${pngB64}`, outFilename);
}

function buildCaseReport(res: AnalyzeResponse) {
  return {
    exported_at: new Date().toISOString(),
    filename: res.filename,
    preset_name: res.preset_name,
    medsam_weight_source: res.medsam_weight_source,
    prompt_mode_used: res.prompt_mode_used,
    preprocess_mode_used: res.preprocess_mode_used,
    orig_shape_hw: res.orig_shape,
    has_tumor: res.has_tumor,
    early_exit: res.early_exit,
    pred_label: res.pred_label,
    tumor_prob: res.tumor_prob,
    confidence_prob: res.confidence_prob,
    class_probs: res.class_probs,
    probability_note: res.probability_note,
    area_px: res.area_px,
    slice_area_pct: res.slice_area_pct,
    area_mm2: res.area_mm2,
    pixel_spacing_mm: res.pixel_spacing_mm,
    is_calibrated: res.is_calibrated,
    calibration_note: res.calibration_note,
    box_orig_clipped: res.box_orig_clipped,
    heatmap_available: res.heatmap_available,
    latency_ms: res.latency_ms,
    timings_ms: res.timings_ms,
    cache_hit: res.cache_hit,
    warnings: res.warnings,
    disclaimer: res.disclaimer,
  };
}

function downloadCaseJson(res: AnalyzeResponse, stem: string): void {
  const blob = new Blob([JSON.stringify(buildCaseReport(res), null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  triggerDownload(url, `${stem}_report.json`, true);
}

export function exportCaseArtifact(
  result: AnalyzeResponse,
  kind: CaseExportKind,
  compositeCanvas?: HTMLCanvasElement | null
): void {
  const stem = safeStem(result.filename);
  if (kind === "overlay") {
    if (compositeCanvas) {
      triggerDownload(compositeCanvas.toDataURL("image/png"), `${stem}_overlay.png`);
    } else if (result.overlay_png_b64) {
      downloadBase64Png(result.overlay_png_b64, `${stem}_overlay.png`);
    }
    return;
  }
  if (kind === "mask") {
    if (result.mask_png_b64) {
      downloadBase64Png(result.mask_png_b64, `${stem}_mask.png`);
    }
    return;
  }
  downloadCaseJson(result, stem);
}

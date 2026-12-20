"use client";

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
  type WheelEvent as ReactWheelEvent,
} from "react";
import type { AnalyzeResponse, InspectResponse, OverlayLayerOptions, ViewMode } from "@/lib/types";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  ColumnsIcon,
  FlameIcon,
  LayersIcon,
  ResetViewIcon,
  SplitSliderIcon,
  XCircleIcon,
  ZoomInIcon,
  ZoomOutIcon,
} from "./Icons";

interface MriCanvasViewerProps {
  preview: InspectResponse | null;
  result: AnalyzeResponse | null;
  loading: boolean;
  error: { code: string; message: string } | null;
  viewMode: ViewMode;
  onViewModeChange: (m: ViewMode) => void;
  layers: OverlayLayerOptions;
  onLayersChange: (next: OverlayLayerOptions) => void;
  onCompositeReady?: (canvas: HTMLCanvasElement | null) => void;
}

function loadB64Image(b64: string | null | undefined): Promise<HTMLImageElement | null> {
  if (!b64) return Promise.resolve(null);
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = `data:image/png;base64,${b64}`;
  });
}

/** Soft high-contrast medical colormap (transparent at low values -> warm gold -> coral rose). */
function heatmapColor(val01: number): [number, number, number, number] {
  const v = Math.max(0, Math.min(1, val01));
  if (v < 0.08) return [0, 0, 0, 0];
  if (v < 0.35) {
    const t = (v - 0.08) / 0.27;
    return [56 + t * 50, 189 + t * 30, 148 - t * 60, Math.round(t * 175)];
  }
  if (v < 0.70) {
    const t = (v - 0.35) / 0.35;
    return [106 + t * 144, 219 - t * 35, 88 - t * 58, Math.round(175 + t * 55)];
  }
  const t = (v - 0.70) / 0.30;
  return [250, 184 - t * 116, 30 + t * 38, Math.round(230 + t * 25)];
}

function drawCompositeToCanvas(
  canvas: HTMLCanvasElement,
  origImg: HTMLImageElement,
  maskImg: HTMLImageElement | null,
  heatmapImg: HTMLImageElement | null,
  result: AnalyzeResponse | null,
  layers: OverlayLayerOptions,
  showRawOnly = false
): void {
  const w = origImg.naturalWidth || 256;
  const h = origImg.naturalHeight || 256;
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(origImg, 0, 0, w, h);

  if (showRawOnly || !result || !result.ok) return;

  // 1. Real LayerCAM / Attention Heatmap layer (only if backend returned real fused_heatmap_1024)
  if (layers.showHeatmap && heatmapImg && !result.early_exit) {
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const octx = off.getContext("2d");
    if (octx) {
      octx.drawImage(heatmapImg, 0, 0, w, h);
      const id = octx.getImageData(0, 0, w, h);
      const d = id.data;
      const hmAlpha = Math.max(0, Math.min(1, layers.heatmapAlpha));
      for (let i = 0; i < d.length; i += 4) {
        const gray = d[i] / 255;
        const [r, g, b, a] = heatmapColor(gray);
        d[i] = r;
        d[i + 1] = g;
        d[i + 2] = b;
        d[i + 3] = Math.round(a * hmAlpha);
      }
      octx.putImageData(id, 0, 0);
      ctx.drawImage(off, 0, 0);
    }
  }

  // Never draw fake mask/box when early_exit or empty mask
  if (result.early_exit || result.mask_is_empty || result.area_px <= 0) return;

  // 2. Binary Segmentation Mask & crisp Contour
  if ((layers.showMask || layers.showContour) && maskImg) {
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const octx = off.getContext("2d");
    if (octx) {
      octx.drawImage(maskImg, 0, 0, w, h);
      const src = octx.getImageData(0, 0, w, h).data;
      const out = octx.createImageData(w, h);
      const dst = out.data;
      const alphaByte = Math.round(Math.max(0, Math.min(1, layers.maskAlpha)) * 255);
      const isEdge = (x: number, y: number): boolean => {
        if (x === 0 || y === 0 || x === w - 1 || y === h - 1) return true;
        return (
          src[((y - 1) * w + x) * 4] < 128 ||
          src[((y + 1) * w + x) * 4] < 128 ||
          src[(y * w + (x - 1)) * 4] < 128 ||
          src[(y * w + (x + 1)) * 4] < 128
        );
      };
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = (y * w + x) * 4;
          if (src[i] >= 128) {
            if (layers.showContour && isEdge(x, y)) {
              dst[i] = 255;
              dst[i + 1] = 112;
              dst[i + 2] = 136;
              dst[i + 3] = 255;
            } else if (layers.showMask) {
              dst[i] = 239;
              dst[i + 1] = 68;
              dst[i + 2] = 68;
              dst[i + 3] = alphaByte;
            }
          }
        }
      }
      octx.putImageData(out, 0, 0);
      ctx.drawImage(off, 0, 0);
    }
  }

  // 3. Clipped Bounding Box
  if (layers.showBox && result.box_orig_clipped) {
    const [x0, y0, x1, y1] = result.box_orig_clipped;
    const lw = Math.max(1.5, Math.min(4, Math.min(w, h) / 190));
    ctx.save();
    ctx.strokeStyle = "#A8DF8E";
    ctx.lineWidth = lw;
    ctx.strokeRect(x0 + 0.5, y0 + 0.5, Math.max(1, x1 - x0), Math.max(1, y1 - y0));
    ctx.restore();
  }
}

export function MriCanvasViewer({
  preview,
  result,
  loading,
  error,
  viewMode,
  onViewModeChange,
  layers,
  onLayersChange,
  onCompositeReady,
}: MriCanvasViewerProps) {
  const origCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const compCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const exportCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const curtainRawRef = useRef<HTMLCanvasElement | null>(null);
  const curtainBoxRef = useRef<HTMLDivElement | null>(null);

  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [curtainPct, setCurtainPct] = useState(52);
  const draggingRef = useRef<{ active: boolean; startX: number; startY: number; origX: number; origY: number }>({
    active: false,
    startX: 0,
    startY: 0,
    origX: 0,
    origY: 0,
  });
  const curtainDraggingRef = useRef(false);

  const [imgs, setImgs] = useState<{
    orig: HTMLImageElement | null;
    mask: HTMLImageElement | null;
    heatmap: HTMLImageElement | null;
  }>({ orig: null, mask: null, heatmap: null });

  const activeOrigB64 = result?.original_png_b64 || preview?.preview_png_b64 || null;
  const activeMaskB64 = result?.mask_png_b64 || null;
  const activeHeatmapB64 = result?.heatmap_png_b64 || null;

  // Decode PNG layers once per new image/result -> subsequent slider updates are 0 ms pure Canvas draws
  useEffect(() => {
    let cancelled = false;
    Promise.all([
      loadB64Image(activeOrigB64),
      loadB64Image(activeMaskB64),
      loadB64Image(activeHeatmapB64),
    ]).then(([orig, mask, heatmap]) => {
      if (!cancelled) {
        setImgs({ orig, mask, heatmap });
      }
    });
    return () => {
      cancelled = true;
    };
  }, [activeOrigB64, activeMaskB64, activeHeatmapB64]);

  // Reset zoom/pan when image source changes
  useEffect(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, [activeOrigB64]);

  // Redraw canvases whenever decoded images, layer settings, or viewMode change
  useEffect(() => {
    if (!imgs.orig) {
      onCompositeReady?.(null);
      return;
    }
    if (origCanvasRef.current) {
      drawCompositeToCanvas(origCanvasRef.current, imgs.orig, null, null, null, layers, true);
    }
    if (curtainRawRef.current) {
      drawCompositeToCanvas(curtainRawRef.current, imgs.orig, null, null, null, layers, true);
    }
    if (compCanvasRef.current) {
      drawCompositeToCanvas(compCanvasRef.current, imgs.orig, imgs.mask, imgs.heatmap, result, layers, false);
      onCompositeReady?.(compCanvasRef.current);
    }
    // Keep hidden export canvas always up to date (even in side-by-side)
    if (!exportCanvasRef.current) {
      exportCanvasRef.current = document.createElement("canvas");
    }
    drawCompositeToCanvas(exportCanvasRef.current, imgs.orig, imgs.mask, imgs.heatmap, result, layers, false);
    if (!compCanvasRef.current) {
      onCompositeReady?.(exportCanvasRef.current);
    }
  }, [imgs, result, layers, viewMode, onCompositeReady]);

  const handleWheel = useCallback((e: ReactWheelEvent<HTMLDivElement>) => {
    if (!activeOrigB64) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    setZoom((z) => Math.max(1, Math.min(6, Number((z * factor).toFixed(2)))));
  }, [activeOrigB64]);

  const handlePointerDown = useCallback((e: ReactPointerEvent<HTMLDivElement>) => {
    if (zoom <= 1 || curtainDraggingRef.current) return;
    draggingRef.current = { active: true, startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y };
    e.currentTarget.setPointerCapture(e.pointerId);
  }, [zoom, pan]);

  const handlePointerMove = useCallback((e: ReactPointerEvent<HTMLDivElement>) => {
    if (curtainDraggingRef.current && curtainBoxRef.current) {
      const rect = curtainBoxRef.current.getBoundingClientRect();
      const pct = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100;
      setCurtainPct(Math.max(0, Math.min(100, pct)));
      return;
    }
    if (!draggingRef.current.active) return;
    setPan({
      x: draggingRef.current.origX + (e.clientX - draggingRef.current.startX),
      y: draggingRef.current.origY + (e.clientY - draggingRef.current.startY),
    });
  }, []);

  const handlePointerUp = useCallback(() => {
    draggingRef.current.active = false;
    curtainDraggingRef.current = false;
  }, []);

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const transformStyle = {
    transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
    transformOrigin: "center center",
    transition: draggingRef.current.active ? "none" : "transform 140ms ease-out",
  };

  const dimsLabel = result?.dimensions_label || preview?.dimensions_label || "";
  const filename = result?.filename || preview?.filename || "";

  return (
    <section className="btd-card flex flex-col min-h-[420px] lg:min-h-0 lg:h-full overflow-hidden">
      {/* Top Toolbar: View Modes + Zoom Controls */}
      <div className="shrink-0 px-3.5 py-2.5 border-b border-line-soft/70 flex flex-wrap items-center justify-between gap-2 bg-brand-cream-tint/60">
        <div className="flex items-center gap-1 bg-white border border-line-soft rounded-full p-0.5" role="tablist" aria-label="View modes">
          {(
            [
              { id: "side-by-side", label: "Song song", icon: ColumnsIcon },
              { id: "overlay", label: "Overlay", icon: LayersIcon },
              { id: "curtain", label: "So sánh kéo", icon: SplitSliderIcon },
            ] as const
          ).map(({ id, label, icon: Icon }) => {
            const active = viewMode === id;
            return (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => onViewModeChange(id)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold transition-all ${
                  active
                    ? "bg-brand-green text-ink-main shadow-sm"
                    : "text-ink-body hover:bg-brand-cream hover:text-ink-main"
                }`}
              >
                <Icon size={13} />
                <span>{label}</span>
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-1.5">
          {filename && (
            <span className="hidden xl:inline-flex items-center gap-1.5 text-[11px] font-mono-num text-ink-body bg-white border border-line-soft rounded-full px-2.5 py-1 max-w-[260px] truncate">
              <span className="truncate">{filename}</span>
              {dimsLabel && <span className="text-ink-muted shrink-0">· {dimsLabel}</span>}
            </span>
          )}
          <div className="inline-flex items-center gap-0.5 bg-white border border-line-soft rounded-full p-0.5">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(1, Number((z / 1.25).toFixed(2))))}
              disabled={!activeOrigB64 || zoom <= 1}
              title="Thu nhỏ"
              className="p-1 rounded-full text-ink-body hover:bg-brand-cream disabled:opacity-35"
            >
              <ZoomOutIcon size={14} />
            </button>
            <span className="px-1.5 text-[11px] font-mono-num font-semibold text-ink-main min-w-[42px] text-center">
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(6, Number((z * 1.25).toFixed(2))))}
              disabled={!activeOrigB64 || zoom >= 6}
              title="Phóng to"
              className="p-1 rounded-full text-ink-body hover:bg-brand-cream disabled:opacity-35"
            >
              <ZoomInIcon size={14} />
            </button>
            <button
              type="button"
              onClick={resetView}
              disabled={!activeOrigB64 || (zoom === 1 && pan.x === 0 && pan.y === 0)}
              title="Đặt lại góc nhìn"
              className="p-1 rounded-full text-ink-body hover:bg-brand-cream disabled:opacity-35"
            >
              <ResetViewIcon size={13} />
            </button>
          </div>
        </div>
      </div>

      {/* Main Dark MRI Canvas Viewport */}
      <div
        className="relative flex-1 min-h-[300px] bg-well overflow-hidden select-none flex items-center justify-center p-2"
        onWheel={handleWheel}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        style={{ cursor: zoom > 1 ? "grab" : "default" }}
      >
        {/* Error State */}
        {error && !activeOrigB64 && (
          <div className="max-w-md mx-auto bg-brand-pink-soft border border-brand-rose rounded-panel p-5 text-center shadow-lg">
            <XCircleIcon size={28} className="text-brand-rose-deep mx-auto mb-2" />
            <div className="inline-flex items-center gap-2 font-bold text-sm text-brand-rose-deep mb-1">
              <span>Lỗi đầu vào</span>
              <span className="font-mono-num text-[11px] bg-brand-pink border border-brand-rose px-2 py-0.5 rounded-full">
                {error.code}
              </span>
            </div>
            <p className="text-xs text-ink-main leading-relaxed">{error.message}</p>
          </div>
        )}

        {/* Empty State */}
        {!error && !activeOrigB64 && !loading && (
          <div className="max-w-sm mx-auto text-center px-6 py-8">
            <div className="w-12 h-12 rounded-2xl bg-white/10 border border-white/15 flex items-center justify-center mx-auto mb-3 text-brand-green">
              <LayersIcon size={22} />
            </div>
            <h2 className="text-sm font-semibold text-white mb-1">Chưa có lát cắt MRI</h2>
            <p className="text-xs text-[#B7C3B2] leading-relaxed">
              Tải ảnh MRI 2D ở thanh bên trái hoặc chọn một <strong className="text-brand-green">Mẫu demo 1-chạm</strong> để xem trước, phóng to và phân vùng tự động.
            </p>
          </div>
        )}

        {/* Loading Overlay */}
        {loading && (
          <div className="absolute inset-0 z-20 bg-well/75 backdrop-blur-sm flex flex-col items-center justify-center gap-3">
            <div className="w-10 h-10 rounded-full border-4 border-brand-green/30 border-t-brand-green animate-spin" />
            <div className="text-xs font-semibold text-white">
              Đang suy luận ViT-LoRA + LayerCAM + MedSAM-LoRA…
            </div>
          </div>
        )}

        {/* Side-by-Side View */}
        {activeOrigB64 && viewMode === "side-by-side" && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 w-full h-full min-h-0">
            <div className="relative flex items-center justify-center bg-[#121512] rounded-xl overflow-hidden border border-white/10 min-h-0">
              <span className="absolute top-2 left-2 z-10 text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-black/65 text-[#E8F1E3] border border-white/15">
                Original MRI
              </span>
              <canvas
                ref={origCanvasRef}
                style={transformStyle}
                className="max-w-full max-h-full w-auto h-auto object-contain"
              />
            </div>
            <div className="relative flex items-center justify-center bg-[#121512] rounded-xl overflow-hidden border border-white/10 min-h-0">
              <span className="absolute top-2 left-2 z-10 text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-black/65 text-brand-green border border-brand-green/40">
                {result ? (result.early_exit ? "No Tumor (Clean)" : "Segmentation Overlay") : "Awaiting Analysis"}
              </span>
              <canvas
                ref={compCanvasRef}
                style={transformStyle}
                className="max-w-full max-h-full w-auto h-auto object-contain"
              />
            </div>
          </div>
        )}

        {/* Single Full Overlay View */}
        {activeOrigB64 && viewMode === "overlay" && (
          <div className="relative w-full h-full flex items-center justify-center overflow-hidden">
            <span className="absolute top-2 left-2 z-10 text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-black/65 text-brand-green border border-brand-green/40">
              {result ? "Full Overlay View" : "Preview Only"}
            </span>
            <canvas
              ref={compCanvasRef}
              style={transformStyle}
              className="max-w-full max-h-full w-auto h-auto object-contain"
            />
          </div>
        )}

        {/* Interactive Before / After Curtain Slider */}
        {activeOrigB64 && viewMode === "curtain" && (
          <div
            ref={curtainBoxRef}
            className="relative inline-flex items-center justify-center max-w-full max-h-full overflow-hidden rounded-xl border border-white/15"
            style={transformStyle}
          >
            <canvas
              ref={compCanvasRef}
              className="block max-w-full max-h-[calc(100vh-220px)] w-auto h-auto"
            />
            <div
              className="absolute inset-0 overflow-hidden pointer-events-none"
              style={{ clipPath: `inset(0 ${100 - curtainPct}% 0 0)` }}
            >
              <canvas
                ref={curtainRawRef}
                className="block max-w-full max-h-[calc(100vh-220px)] w-auto h-auto"
              />
            </div>
            {/* Draggable divider */}
            <div
              role="slider"
              aria-label="Before and after curtain divider"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(curtainPct)}
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "ArrowLeft") setCurtainPct((v) => Math.max(0, v - 4));
                if (e.key === "ArrowRight") setCurtainPct((v) => Math.min(100, v + 4));
              }}
              onPointerDown={(e) => {
                e.stopPropagation();
                curtainDraggingRef.current = true;
                e.currentTarget.setPointerCapture(e.pointerId);
              }}
              style={{ left: `${curtainPct}%` }}
              className="absolute top-0 bottom-0 -translate-x-1/2 w-8 cursor-ew-resize flex items-center justify-center z-10 focus:outline-none"
            >
              <span className="w-0.5 h-full bg-brand-green shadow-[0_0_8px_rgba(168,223,142,0.85)]" />
              <span className="absolute w-7 h-7 rounded-full bg-brand-green text-ink-main border-2 border-white shadow-md flex items-center justify-center">
                <SplitSliderIcon size={14} />
              </span>
            </div>
            <span className="absolute bottom-2 left-2 text-[10px] font-bold px-2 py-0.5 rounded-full bg-black/70 text-white pointer-events-none">
              Trước (Original)
            </span>
            <span className="absolute bottom-2 right-2 text-[10px] font-bold px-2 py-0.5 rounded-full bg-black/70 text-brand-green pointer-events-none">
              Sau (Overlay)
            </span>
          </div>
        )}

        {/* Inline Status Pill Overlay */}
        {result && result.ok && result.early_exit && (
          <div className="absolute bottom-3 left-1/2 -translate-x-1/2 z-10 inline-flex items-center gap-1.5 rounded-full bg-brand-green text-ink-main border border-[#8BC96D] px-3 py-1 text-xs font-bold shadow-md">
            <CheckCircleIcon size={14} />
            Không phát hiện vùng khối u (No Tumor — Early Exit)
          </div>
        )}
        {result && result.ok && !result.early_exit && result.mask_is_empty && (
          <div className="absolute bottom-3 left-1/2 -translate-x-1/2 z-10 inline-flex items-center gap-1.5 rounded-full bg-brand-pink text-brand-rose-deep border border-brand-rose px-3 py-1 text-xs font-bold shadow-md">
            <AlertTriangleIcon size={14} />
            Mặt nạ rỗng (0 px) — không vẽ box/mask giả
          </div>
        )}
      </div>

      {/* Bottom 0ms Client-Side Layer Controls Strip */}
      <div className="shrink-0 px-3.5 py-2.5 border-t border-line-soft/70 bg-brand-cream-tint/60 flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <label className="inline-flex items-center gap-1.5 text-xs font-semibold text-ink-main cursor-pointer bg-white border border-line-soft rounded-full px-2.5 py-1 hover:border-brand-green">
            <input
              type="checkbox"
              checked={layers.showMask}
              onChange={(e) => onLayersChange({ ...layers, showMask: e.target.checked })}
              className="accent-[#63A844]"
            />
            <span className="w-2.5 h-2.5 rounded-sm bg-[#EF4444]/80 border border-[#DC2626]" />
            Mask
          </label>
          <label className="inline-flex items-center gap-1.5 text-xs font-semibold text-ink-main cursor-pointer bg-white border border-line-soft rounded-full px-2.5 py-1 hover:border-brand-green">
            <input
              type="checkbox"
              checked={layers.showContour}
              onChange={(e) => onLayersChange({ ...layers, showContour: e.target.checked })}
              className="accent-[#63A844]"
            />
            Viền
          </label>
          <label className="inline-flex items-center gap-1.5 text-xs font-semibold text-ink-main cursor-pointer bg-white border border-line-soft rounded-full px-2.5 py-1 hover:border-brand-green">
            <input
              type="checkbox"
              checked={layers.showBox}
              onChange={(e) => onLayersChange({ ...layers, showBox: e.target.checked })}
              className="accent-[#63A844]"
            />
            <span className="w-2.5 h-2.5 rounded-sm border-2 border-[#7CC75C]" />
            Box
          </label>
          <label
            title={
              result?.early_exit
                ? "Early Exit — không sinh bản đồ nhiệt LayerCAM"
                : result && !result.heatmap_available
                ? "Không có bản đồ nhiệt từ mô hình"
                : "Bản đồ nhiệt LayerCAM / Attention thật từ pipeline"
            }
            className={`inline-flex items-center gap-1.5 text-xs font-semibold rounded-full px-2.5 py-1 border ${
              result && !result.heatmap_available
                ? "bg-white/60 border-line-soft text-ink-muted cursor-not-allowed"
                : "bg-white border-line-soft text-ink-main cursor-pointer hover:border-brand-rose"
            }`}
          >
            <input
              type="checkbox"
              checked={layers.showHeatmap}
              disabled={Boolean(result && !result.heatmap_available)}
              onChange={(e) => onLayersChange({ ...layers, showHeatmap: e.target.checked })}
              className="accent-[#DC627B]"
            />
            <FlameIcon size={12} className="text-brand-rose-deep" />
            LayerCAM
          </label>
        </div>

        <div className="flex items-center gap-2 min-w-[180px] flex-1 max-w-[260px]">
          <span className="text-[11px] font-semibold text-ink-body whitespace-nowrap">
            Opacity <span className="font-mono-num text-ink-main">{Math.round(layers.maskAlpha * 100)}%</span>
          </span>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={layers.maskAlpha}
            aria-label="Mask Opacity"
            onChange={(e) => onLayersChange({ ...layers, maskAlpha: Number(e.target.value) })}
            className="flex-1 accent-[#63A844] cursor-pointer"
          />
        </div>
      </div>
    </section>
  );
}

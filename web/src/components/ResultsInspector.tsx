"use client";

import type { AnalyzeResponse } from "@/lib/types";
import { exportCaseArtifact } from "@/lib/export";
import { AlertTriangleIcon, CheckCircleIcon, DownloadIcon, XCircleIcon } from "./Icons";

interface ResultsInspectorProps {
  result: AnalyzeResponse | null;
  error: { code: string; message: string } | null;
  hasPreview: boolean;
  compositeCanvas: HTMLCanvasElement | null;
}

function orderedProbs(probs: Record<string, number>): Array<[string, number]> {
  const pref4 = ["Glioma", "Meningioma", "Pituitary", "No Tumor"];
  const pref2 = ["Tumor", "No Tumor"];
  const keys = Object.keys(probs);
  if (keys.length === 4 && pref4.every((k) => k in probs)) return pref4.map((k) => [k, probs[k]]);
  if (keys.length === 2 && pref2.every((k) => k in probs)) return pref2.map((k) => [k, probs[k]]);
  return Object.entries(probs).sort((a, b) => b[1] - a[1]);
}

export function ResultsInspector({
  result,
  error,
  hasPreview,
  compositeCanvas,
}: ResultsInspectorProps) {
  if (error) {
    return (
      <aside className="btd-card p-3.5 flex flex-col gap-3 lg:h-full lg:overflow-y-auto">
        <div className="text-[11px] font-bold uppercase tracking-wider text-ink-muted">
          Kết quả phân tích
        </div>
        <div className="rounded-panel bg-brand-pink-soft border border-brand-rose p-3.5">
          <div className="flex items-center justify-between gap-2 flex-wrap mb-1.5">
            <span className="inline-flex items-center gap-1.5 text-xs font-bold text-brand-rose-deep">
              <XCircleIcon size={15} />
              Lỗi xử lý
            </span>
            <span className="font-mono-num text-[10px] font-bold px-2 py-0.5 rounded-full bg-brand-pink border border-brand-rose text-brand-rose-deep">
              {error.code}
            </span>
          </div>
          <p className="text-xs text-ink-main leading-relaxed">{error.message}</p>
          <p className="text-[11px] text-brand-rose-deep mt-2">
            Toàn bộ kết quả cũ đã được xóa sạch an toàn — không hiển thị dữ liệu giả lập.
          </p>
        </div>
      </aside>
    );
  }

  if (!result || !result.ok) {
    return (
      <aside className="btd-card p-3.5 flex flex-col gap-3 lg:h-full lg:overflow-y-auto">
        <div className="text-[11px] font-bold uppercase tracking-wider text-ink-muted">
          Kết quả phân tích
        </div>
        <div className="rounded-panel bg-brand-cream-tint border border-dashed border-line-strong p-4">
          <span
            className={`inline-flex items-center gap-1.5 text-xs font-bold px-2.5 py-1 rounded-full ${
              hasPreview
                ? "bg-brand-green-soft text-brand-green-deep border border-brand-green"
                : "bg-white text-ink-body border border-line-soft"
            }`}
          >
            {hasPreview ? "Sẵn sàng chạy mô hình" : "Chưa phân tích"}
          </span>
          <p className="text-xs text-ink-body mt-2.5 leading-relaxed">
            {hasPreview
              ? "Nhấn nút Chạy phân tích (màu xanh lá) để thực thi ViT-LoRA, bản đồ nhiệt LayerCAM và MedSAM-LoRA."
              : "Tải lên ảnh MRI hoặc chọn một mẫu demo bên trái để xem dự đoán, diện tích và xuất báo cáo."}
          </p>
        </div>
        <div className="rounded-panel bg-brand-cream-tint border border-line-soft p-3 text-xs text-ink-body space-y-2">
          <div className="text-[11px] font-bold uppercase tracking-wider text-ink-muted">
            Đầu ra nghiên cứu
          </div>
          <ul className="space-y-1.5 text-[11px]">
            <li className="flex gap-2">
              <span className="w-1.5 h-1.5 rounded-full bg-brand-green mt-1.5 shrink-0" />
              Sàng lọc Có u / Không có u (Early Exit)
            </li>
            <li className="flex gap-2">
              <span className="w-1.5 h-1.5 rounded-full bg-brand-green mt-1.5 shrink-0" />
              Xác suất từng lớp &amp; bản đồ nhiệt LayerCAM
            </li>
            <li className="flex gap-2">
              <span className="w-1.5 h-1.5 rounded-full bg-brand-green mt-1.5 shrink-0" />
              Diện tích pixel (px) &amp; mm² khi có hiệu chuẩn
            </li>
            <li className="flex gap-2">
              <span className="w-1.5 h-1.5 rounded-full bg-brand-rose mt-1.5 shrink-0" />
              Tải ảnh Overlay PNG, Mask PNG &amp; Báo cáo JSON
            </li>
          </ul>
        </div>
      </aside>
    );
  }

  const isTumor = result.has_tumor && !result.early_exit;
  const probs = orderedProbs(result.class_probs);

  return (
    <aside className="btd-card p-3.5 flex flex-col gap-2.5 lg:h-full lg:overflow-y-auto">
      {/* Verdict Card */}
      <div
        className={`rounded-panel p-3 border ${
          isTumor
            ? "bg-brand-pink-soft border-brand-rose"
            : "bg-brand-green-soft border-brand-green"
        }`}
      >
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
              isTumor
                ? "bg-brand-pink border border-brand-rose text-brand-rose-deep"
                : "bg-brand-green border border-[#8BC96D] text-ink-main"
            }`}
          >
            {isTumor ? <AlertTriangleIcon size={12} /> : <CheckCircleIcon size={12} />}
            {isTumor ? "Có u / Tumor" : "Không có u"}
          </span>
          <span className="font-mono-num text-[10px] font-bold px-2 py-0.5 rounded-full bg-white border border-line-soft text-ink-body">
            {result.early_exit ? "Early Exit" : result.prompt_mode_used || "auto"}
          </span>
        </div>
        <div className="flex items-baseline justify-between gap-2 mt-2">
          <span className="text-lg font-bold text-ink-main truncate">{result.pred_label}</span>
          <span className="font-mono-num text-base font-bold text-ink-main">
            {(result.confidence_prob * 100).toFixed(2)}%
          </span>
        </div>
        <p className="text-[11px] text-ink-body mt-1 leading-snug">
          P(Có u):{" "}
          <strong className={`font-mono-num ${isTumor ? "text-brand-rose-deep" : "text-brand-green-deep"}`}>
            {(result.tumor_prob * 100).toFixed(2)}%
          </strong>
        </p>
      </div>

      {/* Multiclass Probabilities */}
      <div className="rounded-panel bg-brand-cream-tint border border-line-soft p-2.5">
        <div className="text-[10px] font-bold uppercase tracking-wider text-ink-muted mb-2">
          Phân phối xác suất ({result.num_classes} lớp)
        </div>
        <div className="space-y-1.5">
          {probs.map(([cls, val]) => {
            const pct = Math.max(0, Math.min(100, val * 100));
            const isTop = cls === result.pred_label;
            const barColor = isTop
              ? cls.toLowerCase() === "no tumor"
                ? "bg-brand-green"
                : "bg-brand-rose"
              : "bg-[#C7D9BE]";
            return (
              <div key={cls}>
                <div className="flex justify-between text-[11px] mb-0.5">
                  <span className={isTop ? "font-bold text-ink-main" : "text-ink-body"}>{cls}</span>
                  <span className="font-mono-num font-semibold text-ink-main">{pct.toFixed(2)}%</span>
                </div>
                <div className="h-1.5 rounded-full bg-[#E5EFE0] overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${barColor}`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
        <p className="text-[10px] text-ink-muted mt-2 leading-snug border-l-2 border-brand-green pl-2">
          {result.probability_note}
        </p>
      </div>

      {/* Tumor Area Metrics */}
      <div className="rounded-panel bg-brand-cream-tint border border-line-soft p-2.5">
        <div className="text-[10px] font-bold uppercase tracking-wider text-ink-muted mb-1.5">
          Diện tích khối u
        </div>
        <div className="grid grid-cols-2 gap-2 mb-2">
          <div className="bg-white border border-line-soft rounded-lg px-2.5 py-1.5">
            <div className="text-[10px] text-ink-muted">Pixel</div>
            <div className="font-mono-num text-sm font-bold text-ink-main">
              {result.area_px.toLocaleString()} px
            </div>
          </div>
          <div className="bg-white border border-line-soft rounded-lg px-2.5 py-1.5">
            <div className="text-[10px] text-ink-muted">% Lát cắt</div>
            <div className="font-mono-num text-sm font-bold text-ink-main">
              {result.slice_area_pct.toFixed(2)}%
            </div>
          </div>
        </div>
        <div
          className={`rounded-lg px-2.5 py-1.5 text-[11px] border ${
            result.is_calibrated && result.area_mm2 !== null
              ? "bg-brand-green-soft border-brand-green text-brand-green-deep"
              : "bg-brand-pink-soft border-line-pink text-ink-body"
          }`}
        >
          {result.is_calibrated && result.area_mm2 !== null ? (
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold">Diện tích vật lý</span>
              <strong className="font-mono-num text-sm">{result.area_mm2.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })} mm²</strong>
            </div>
          ) : (
            <span className="font-medium">{result.calibration_note}</span>
          )}
        </div>
      </div>

      {/* Telemetry & Provenance */}
      <div className="grid grid-cols-2 gap-1.5 text-[11px]">
        <div className="bg-brand-cream-tint border border-line-soft rounded-lg px-2 py-1.5">
          <div className="text-[9px] uppercase font-bold text-ink-muted">Độ trễ</div>
          <div className="font-mono-num font-bold text-ink-main">{result.latency_ms.toFixed(0)} ms</div>
        </div>
        <div className="bg-brand-cream-tint border border-line-soft rounded-lg px-2 py-1.5">
          <div className="text-[9px] uppercase font-bold text-ink-muted">Cache</div>
          <div className="font-bold text-ink-main">
            {result.early_exit ? "Bỏ qua" : result.cache_hit ? "HIT" : "MISS"}
          </div>
        </div>
        <div className="col-span-2 bg-brand-cream-tint border border-line-soft rounded-lg px-2 py-1.5 flex items-center justify-between gap-2">
          <span className="text-[9px] uppercase font-bold text-ink-muted">Trọng số</span>
          <span
            className={`font-mono-num text-[10px] font-bold px-2 py-0.5 rounded-full ${
              result.medsam_weight_source === "medsam_base_fallback"
                ? "bg-brand-pink text-brand-rose-deep border border-brand-rose"
                : "bg-brand-green-soft text-brand-green-deep border border-brand-green"
            }`}
          >
            {result.medsam_weight_source}
          </span>
        </div>
      </div>

      {/* Warnings if any */}
      {result.warnings.length > 0 && (
        <div className="rounded-lg bg-brand-pink-soft border border-line-pink px-2.5 py-1.5 text-[10px] text-ink-main space-y-0.5">
          {result.warnings.map((w, idx) => (
            <div key={idx}>• {w}</div>
          ))}
        </div>
      )}

      {/* Export Actions */}
      <div className="pt-2 border-t border-line-soft/70 mt-auto">
        <div className="text-[10px] font-bold uppercase tracking-wider text-ink-muted mb-1.5">
          Xuất kết quả
        </div>
        <div className="grid grid-cols-3 gap-1.5">
          <button
            type="button"
            onClick={() => exportCaseArtifact(result, "overlay", compositeCanvas)}
            className="btd-btn-tertiary px-2 py-1.5 text-[11px]"
          >
            <DownloadIcon size={12} />
            Overlay
          </button>
          <button
            type="button"
            disabled={!result.mask_png_b64}
            onClick={() => exportCaseArtifact(result, "mask")}
            className="btd-btn-tertiary px-2 py-1.5 text-[11px]"
          >
            <DownloadIcon size={12} />
            Mask
          </button>
          <button
            type="button"
            onClick={() => exportCaseArtifact(result, "json")}
            className="btd-btn-tertiary px-2 py-1.5 text-[11px]"
          >
            <DownloadIcon size={12} />
            JSON
          </button>
        </div>
      </div>
    </aside>
  );
}

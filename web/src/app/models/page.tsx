"use client";

import { useEffect, useState } from "react";
import { fetchPresets } from "@/lib/api";
import type { PresetEntry } from "@/lib/types";
import { CheckCircleIcon, CpuIcon, ShieldIcon } from "@/components/Icons";

export default function ModelsPage() {
  const [presets, setPresets] = useState<PresetEntry[]>([]);
  const [disclaimer, setDisclaimer] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    fetchPresets(ctrl.signal)
      .then((data) => {
        setPresets(data.presets);
        setDisclaimer(data.disclaimer);
      })
      .catch(() => {
        setError("Không thể tải thông tin mô hình từ FastAPI backend (:8000).");
      });
    return () => ctrl.abort();
  }, []);

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="btd-card p-5">
        <h1 className="text-lg font-bold text-ink-main flex items-center gap-2">
          <CpuIcon size={20} className="text-brand-green-deep" />
          Thông tin Mô hình, Preset &amp; Kiến trúc Auto-Only
        </h1>
        <p className="text-xs text-ink-muted mt-1 max-w-3xl leading-relaxed">
          Toàn bộ suy luận chạy trên pipeline thực tế <strong className="text-ink-main">ViT-LoRA → Early Exit / LayerCAM Auto-Prompt → MedSAM-LoRA</strong> qua REST API FastAPI cục bộ (<code className="font-mono-num">local_files_only=True</code>). Không có dữ liệu hoặc dự đoán giả lập.
        </p>
      </div>

      {error && (
        <div className="rounded-panel bg-brand-pink-soft border border-brand-rose p-4 text-xs text-brand-rose-deep font-semibold">
          {error}
        </div>
      )}

      {/* 4 Preset Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {presets.map((p) => {
          const isFallback = p.status.medsam_weight_source === "medsam_base_fallback";
          return (
            <article key={p.key} className="btd-card btd-card-hover p-5 flex flex-col gap-3">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="font-mono-num text-xs font-bold px-2.5 py-0.5 rounded-full bg-brand-green text-ink-main">
                      {p.key}
                    </span>
                    <span
                      className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${
                        p.status.state === "loaded"
                          ? "bg-brand-green-soft border-brand-green text-brand-green-deep"
                          : isFallback
                          ? "bg-brand-pink border-brand-rose text-brand-rose-deep"
                          : "bg-brand-cream-tint border-line-soft text-ink-body"
                      }`}
                    >
                      {p.status.state === "loaded"
                        ? "Đã nạp (Loaded)"
                        : isFallback
                        ? "Base Fallback"
                        : "Lazy Ready"}
                    </span>
                  </div>
                  <h2 className="text-sm font-bold text-ink-main mt-2">{p.label}</h2>
                  <p className="text-xs text-ink-body mt-0.5 leading-relaxed">{p.description}</p>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2 text-[11px] bg-brand-cream-tint border border-line-soft rounded-panel p-3">
                <div>
                  <div className="text-[10px] uppercase font-bold text-ink-muted">Số lớp</div>
                  <div className="font-mono-num font-semibold text-ink-main">{p.num_classes} lớp</div>
                </div>
                <div>
                  <div className="text-[10px] uppercase font-bold text-ink-muted">Tiền xử lý</div>
                  <div className="font-mono-num font-semibold text-ink-main">{p.default_preprocess_mode}</div>
                </div>
                <div>
                  <div className="text-[10px] uppercase font-bold text-ink-muted">Nguồn MedSAM</div>
                  <div className={`font-mono-num font-bold ${isFallback ? "text-brand-rose-deep" : "text-brand-green-deep"}`}>
                    {p.status.medsam_weight_source}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] uppercase font-bold text-ink-muted">Pixel Spacing</div>
                  <div className="font-mono-num font-semibold text-ink-main">
                    {p.default_pixel_spacing_mm
                      ? `${p.default_pixel_spacing_mm[0]}×${p.default_pixel_spacing_mm[1]} mm`
                      : "Chưa hiệu chuẩn"}
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap gap-2 text-[11px]">
                <span className="inline-flex items-center gap-1 rounded-full bg-white border border-line-soft px-2.5 py-0.5">
                  <CheckCircleIcon size={12} className={p.status.vit_ckpt_exists ? "text-brand-green-deep" : "text-brand-rose-deep"} />
                  ViT-LoRA {p.status.vit_ckpt_exists ? "OK" : "Thiếu"}
                </span>
                <span className="inline-flex items-center gap-1 rounded-full bg-white border border-line-soft px-2.5 py-0.5">
                  <CheckCircleIcon size={12} className={p.status.medsam_base_ckpt_exists ? "text-brand-green-deep" : "text-brand-rose-deep"} />
                  MedSAM Base {p.status.medsam_base_ckpt_exists ? "OK" : "Thiếu"}
                </span>
                <span className="inline-flex items-center gap-1 rounded-full bg-white border border-line-soft px-2.5 py-0.5">
                  <CheckCircleIcon size={12} className={p.status.medsam_lora_ckpt_exists ? "text-brand-green-deep" : "text-brand-rose-deep"} />
                  MedSAM-LoRA {p.status.medsam_lora_ckpt_exists ? "OK" : "Fallback"}
                </span>
              </div>
            </article>
          );
        })}
      </div>

      {/* Research Disclaimer */}
      <div className="btd-card p-4 bg-brand-pink-soft border-line-pink flex items-start gap-3">
        <ShieldIcon size={18} className="text-brand-rose-deep mt-0.5" />
        <div className="text-xs text-ink-main leading-relaxed">
          <strong className="text-brand-rose-deep">Tuyên bố nghiên cứu &amp; hỗ trợ quyết định lâm sàng: </strong>
          {disclaimer ||
            "Công cụ chỉ phục vụ mục đích nghiên cứu học thuật và hỗ trợ sàng lọc, khoanh vùng sơ bộ trên ảnh MRI 2D; KHÔNG thay thế chẩn đoán lâm sàng của bác sĩ chuyên khoa."}
        </div>
      </div>
    </div>
  );
}

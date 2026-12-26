"use client";

import { useRef, useState, type DragEvent } from "react";
import type { DemoSample, PresetEntry } from "@/lib/types";
import { PlayIcon, RulerIcon, TrashIcon, UploadIcon } from "./Icons";

interface WorkspaceSidebarProps {
  presets: PresetEntry[];
  samples: DemoSample[];
  selectedPreset: string;
  onPresetChange: (key: string) => void;
  dyMm: string;
  dxMm: string;
  onDyChange: (v: string) => void;
  onDxChange: (v: string) => void;
  activeFile: File | null;
  activeSampleId: string | null;
  loading: boolean;
  onFilePicked: (file: File) => void;
  onSamplePicked: (sample: DemoSample) => void;
  onRun: () => void;
  onClear: () => void;
}

export function WorkspaceSidebar({
  presets,
  samples,
  selectedPreset,
  onPresetChange,
  dyMm,
  dxMm,
  onDyChange,
  onDxChange,
  activeFile,
  activeSampleId,
  loading,
  onFilePicked,
  onSamplePicked,
  onRun,
  onClear,
}: WorkspaceSidebarProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragOver, setDragOver] = useState(false);

  const curPreset = presets.find((p) => p.key === selectedPreset);
  const canRun = Boolean(activeFile || activeSampleId) && !loading;

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    const f = e.dataTransfer.files?.[0];
    if (f) onFilePicked(f);
  };

  return (
    <aside className="btd-card flex flex-col gap-3 p-3.5 lg:h-full lg:overflow-y-auto shrink-0">
      {/* 1. Drag & Drop MRI Upload */}
      <div>
        <div className="text-[11px] font-bold uppercase tracking-wider text-ink-muted mb-1.5">
          1. Tải ảnh MRI 2D
        </div>
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              inputRef.current?.click();
            }
          }}
          className={`rounded-panel border-[1.5px] border-dashed px-3 py-3 text-center cursor-pointer transition-all ${
            dragOver
              ? "border-brand-green bg-brand-green-soft scale-[1.01]"
              : "border-line-strong bg-brand-cream-tint hover:border-brand-green hover:bg-brand-cream"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onFilePicked(f);
              e.target.value = "";
            }}
          />
          <UploadIcon size={18} className="mx-auto text-brand-green-deep mb-1" />
          <div className="text-xs font-semibold text-ink-main truncate">
            {activeFile ? activeFile.name : "Kéo thả hoặc nhấn chọn ảnh"}
          </div>
          <div className="text-[10px] text-ink-muted mt-0.5">
            PNG · JPG · BMP · TIF · WEBP
          </div>
        </div>
      </div>

      {/* 2. Model Preset */}
      <div>
        <label htmlFor="btd-preset-select" className="block text-[11px] font-bold uppercase tracking-wider text-ink-muted mb-1.5">
          2. Bộ trọng số (Preset)
        </label>
        <select
          id="btd-preset-select"
          value={selectedPreset}
          onChange={(e) => onPresetChange(e.target.value)}
          className="btd-input text-xs font-semibold py-2 pr-7"
        >
          {presets.map((p) => (
            <option key={p.key} value={p.key}>
              {p.label}
            </option>
          ))}
        </select>
        {curPreset?.status.medsam_weight_source === "medsam_base_fallback" && (
          <div className="mt-1.5 text-[11px] rounded-lg px-2 py-1 bg-brand-pink-soft border border-line-pink text-brand-rose-deep font-medium">
            Dùng <span className="font-mono-num font-bold">medsam_base_fallback</span> (thiếu LoRA cục bộ).
          </div>
        )}
      </div>

      {/* 3. Optional Pixel Spacing Calibration */}
      <div>
        <div className="flex items-center gap-1 text-[11px] font-bold uppercase tracking-wider text-ink-muted mb-1.5">
          <RulerIcon size={12} />
          <span>3. Hiệu chuẩn (mm/px)</span>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <div>
            <label htmlFor="btd-dy" className="block text-[10px] font-semibold text-ink-body mb-0.5">
              dy (mm/px)
            </label>
            <input
              id="btd-dy"
              type="text"
              inputMode="decimal"
              value={dyMm}
              onChange={(e) => onDyChange(e.target.value)}
              placeholder="Trống"
              className="btd-input text-xs py-1.5 font-mono-num"
            />
          </div>
          <div>
            <label htmlFor="btd-dx" className="block text-[10px] font-semibold text-ink-body mb-0.5">
              dx (mm/px)
            </label>
            <input
              id="btd-dx"
              type="text"
              inputMode="decimal"
              value={dxMm}
              onChange={(e) => onDxChange(e.target.value)}
              placeholder="Trống"
              className="btd-input text-xs py-1.5 font-mono-num"
            />
          </div>
        </div>
        <p className="text-[10px] text-ink-muted mt-1 leading-snug">
          Để trống nếu chưa có thông tin hiệu chuẩn (không suy diễn mm²).
        </p>
      </div>

      {/* Primary / Secondary Action Buttons */}
      <div className="flex flex-col gap-2">
        <button
          id="btd-run-btn"
          type="button"
          onClick={onRun}
          disabled={!canRun}
          className="btd-btn-primary w-full"
        >
          <PlayIcon size={14} />
          <span>{loading ? "Đang phân tích…" : "Chạy phân tích"}</span>
        </button>
        <button
          id="btd-clear-btn"
          type="button"
          onClick={onClear}
          disabled={loading}
          className="btd-btn-secondary w-full py-1.5 text-xs"
        >
          <TrashIcon size={13} />
          <span>Xóa / Đặt lại</span>
        </button>
      </div>

      {/* Curated Held-Out Real Demo Samples */}
      {samples.length > 0 && (
        <div className="pt-2 border-t border-line-soft/70 flex-1 min-h-0 flex flex-col">
          <div className="text-[11px] font-bold uppercase tracking-wider text-ink-muted mb-1.5">
            Mẫu MRI Demo (Held-out)
          </div>
          <div className="flex flex-col gap-1.5">
            {samples.map((s) => {
              const selected = activeSampleId === s.id && !activeFile;
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => onSamplePicked(s)}
                  className={`flex items-center gap-2 p-1.5 rounded-ctl border text-left transition-all ${
                    selected
                      ? "bg-brand-green-soft border-brand-green shadow-sm"
                      : "bg-white border-line-soft hover:bg-brand-cream hover:border-brand-green"
                  }`}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={s.image_url}
                    alt={s.label}
                    className="w-9 h-9 rounded-lg object-cover bg-well shrink-0 border border-line-soft"
                  />
                  <div className="min-w-0 flex-1 leading-tight">
                    <div className="text-[11px] font-semibold text-ink-main truncate">{s.label}</div>
                    <div className="text-[10px] font-mono-num text-ink-muted truncate">
                      {s.preset}
                      {s.pixel_spacing_mm ? ` · ${s.pixel_spacing_mm[0]}×${s.pixel_spacing_mm[1]} mm` : ""}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </aside>
  );
}

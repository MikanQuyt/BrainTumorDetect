"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { MriCanvasViewer } from "@/components/MriCanvasViewer";
import { ResultsInspector } from "@/components/ResultsInspector";
import { WorkspaceSidebar } from "@/components/WorkspaceSidebar";
import { analyzeMri, ApiClientError, fetchPresets, inspectMri } from "@/lib/api";
import { appendHistoryFromResult } from "@/lib/history";
import type {
  AnalyzeResponse,
  DemoSample,
  InspectResponse,
  OverlayLayerOptions,
  PresetEntry,
  ViewMode,
} from "@/lib/types";

const DEFAULT_LAYERS: OverlayLayerOptions = {
  maskAlpha: 0.42,
  showMask: true,
  showContour: true,
  showBox: true,
  showHeatmap: false,
  heatmapAlpha: 0.55,
};

export default function WorkspacePage() {
  const [presets, setPresets] = useState<PresetEntry[]>([]);
  const [samples, setSamples] = useState<DemoSample[]>([]);
  const [selectedPreset, setSelectedPreset] = useState("brisc2025");
  const [dyMm, setDyMm] = useState("");
  const [dxMm, setDxMm] = useState("");

  const [activeFile, setActiveFile] = useState<File | null>(null);
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null);
  const [preview, setPreview] = useState<InspectResponse | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [error, setError] = useState<{ code: string; message: string } | null>(null);
  const [loading, setLoading] = useState(false);

  const [viewMode, setViewMode] = useState<ViewMode>("side-by-side");
  const [layers, setLayers] = useState<OverlayLayerOptions>(DEFAULT_LAYERS);
  const [compositeCanvas, setCompositeCanvas] = useState<HTMLCanvasElement | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    fetchPresets(ctrl.signal)
      .then((data) => {
        setPresets(data.presets);
        setSamples(data.samples);
        setSelectedPreset(data.default_preset || "brisc2025");
        const def = data.presets.find((p) => p.key === (data.default_preset || "brisc2025"));
        if (def?.default_pixel_spacing_mm) {
          setDyMm(String(def.default_pixel_spacing_mm[0]));
          setDxMm(String(def.default_pixel_spacing_mm[1]));
        }
      })
      .catch((err) => {
        if (err instanceof Error && err.name === "AbortError") return;
        setError({
          code: "API_OFFLINE",
          message: "Không thể kết nối FastAPI backend tại http://127.0.0.1:8000. Hãy khởi chạy `python -m app.api_server`.",
        });
      });
    return () => ctrl.abort();
  }, []);

  const clearTransientResults = useCallback(() => {
    setResult(null);
    setError(null);
  }, []);

  const handlePresetChange = useCallback(
    (nextPreset: string) => {
      setSelectedPreset(nextPreset);
      const entry = presets.find((p) => p.key === nextPreset);
      if (entry?.default_pixel_spacing_mm) {
        setDyMm(String(entry.default_pixel_spacing_mm[0]));
        setDxMm(String(entry.default_pixel_spacing_mm[1]));
      } else {
        setDyMm("");
        setDxMm("");
      }
      if (result && result.preset_name !== nextPreset) {
        setResult(null);
      }
      setError(null);
    },
    [presets, result]
  );

  const handleFilePicked = useCallback(
    async (file: File) => {
      abortRef.current?.abort();
      clearTransientResults();
      setActiveSampleId(null);
      setActiveFile(file);
      setPreview(null);
      try {
        const res = await inspectMri(file);
        setPreview(res);
      } catch (err) {
        setPreview(null);
        if (err instanceof ApiClientError) {
          setError({ code: err.code, message: err.message });
        } else {
          setError({ code: "INVALID_INPUT", message: "Không thể kiểm tra tệp ảnh tải lên." });
        }
      }
    },
    [clearTransientResults]
  );

  const handleSamplePicked = useCallback(
    async (sample: DemoSample) => {
      abortRef.current?.abort();
      clearTransientResults();
      setActiveFile(null);
      setActiveSampleId(sample.id);
      setSelectedPreset(sample.preset);
      if (sample.pixel_spacing_mm) {
        setDyMm(String(sample.pixel_spacing_mm[0]));
        setDxMm(String(sample.pixel_spacing_mm[1]));
      } else {
        setDyMm("");
        setDxMm("");
      }
      setPreview(null);
      try {
        const inspected = await inspectMri(sample);
        setPreview(inspected);
      } catch (err) {
        setPreview(null);
        if (err instanceof ApiClientError) {
          setError({ code: err.code, message: err.message });
        } else {
          setError({ code: "SAMPLE_UNAVAILABLE", message: `Không thể tải ảnh mẫu ${sample.filename}.` });
        }
      }
    },
    [clearTransientResults]
  );

  const handleRun = useCallback(async () => {
    if (!activeFile && !activeSampleId) return;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const res = await analyzeMri(
        {
          file: activeFile,
          sampleId: activeFile ? null : activeSampleId,
          preset: selectedPreset,
          dyMm,
          dxMm,
          includeHeatmap: true,
        },
        ctrl.signal
      );
      setResult(res);
      if (res.early_exit || !res.heatmap_available) {
        setLayers((prev) => ({ ...prev, showHeatmap: false }));
      }
      void appendHistoryFromResult(res);
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") return;
      setResult(null);
      if (err instanceof ApiClientError) {
        setError({ code: err.code, message: err.message });
      } else {
        setError({ code: "INFERENCE_ERROR", message: "Không thể hoàn tất suy luận từ máy chủ." });
      }
    } finally {
      setLoading(false);
    }
  }, [activeFile, activeSampleId, selectedPreset, dyMm, dxMm]);

  const handleClear = useCallback(() => {
    abortRef.current?.abort();
    setActiveFile(null);
    setActiveSampleId(null);
    setPreview(null);
    setResult(null);
    setError(null);
    setLoading(false);
    setLayers(DEFAULT_LAYERS);
    const entry = presets.find((p) => p.key === selectedPreset);
    if (entry?.default_pixel_spacing_mm) {
      setDyMm(String(entry.default_pixel_spacing_mm[0]));
      setDxMm(String(entry.default_pixel_spacing_mm[1]));
    } else {
      setDyMm("");
      setDxMm("");
    }
  }, [presets, selectedPreset]);

  return (
    <div className="flex-1 min-h-0 p-3 sm:p-3.5 grid grid-cols-1 lg:grid-cols-[260px_minmax(0,1fr)_292px] gap-3.5 overflow-y-auto lg:overflow-hidden">
      <WorkspaceSidebar
        presets={presets}
        samples={samples}
        selectedPreset={selectedPreset}
        onPresetChange={handlePresetChange}
        dyMm={dyMm}
        dxMm={dxMm}
        onDyChange={setDyMm}
        onDxChange={setDxMm}
        activeFile={activeFile}
        activeSampleId={activeSampleId}
        loading={loading}
        onFilePicked={handleFilePicked}
        onSamplePicked={handleSamplePicked}
        onRun={handleRun}
        onClear={handleClear}
      />

      <MriCanvasViewer
        preview={preview}
        result={result}
        loading={loading}
        error={error}
        viewMode={viewMode}
        onViewModeChange={setViewMode}
        layers={layers}
        onLayersChange={setLayers}
        onCompositeReady={setCompositeCanvas}
      />

      <ResultsInspector
        result={result}
        error={error}
        hasPreview={Boolean(preview)}
        compositeCanvas={compositeCanvas}
      />
    </div>
  );
}

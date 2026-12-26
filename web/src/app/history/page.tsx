"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { loadHistory, removeHistoryCase } from "@/lib/history";
import type { HistoryCase } from "@/lib/types";
import { AlertTriangleIcon, CheckCircleIcon, HistoryIcon, TrashIcon } from "@/components/Icons";

export default function HistoryPage() {
  const [items, setItems] = useState<HistoryCase[]>([]);
  const [query, setQuery] = useState("");
  const [selectedIds, setSelectedIds] = useState<string[]>([]);

  useEffect(() => {
    setItems(loadHistory());
  }, []);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (i) =>
        i.filename.toLowerCase().includes(q) ||
        i.pred_label.toLowerCase().includes(q) ||
        i.preset_name.toLowerCase().includes(q)
    );
  }, [items, query]);

  const toggleSelect = (id: string) => {
    setSelectedIds((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= 2) return [prev[1], id];
      return [...prev, id];
    });
  };

  const compareA = items.find((i) => i.id === selectedIds[0]) || null;
  const compareB = items.find((i) => i.id === selectedIds[1]) || null;

  const handleDelete = (id: string) => {
    setItems(removeHistoryCase(id));
    setSelectedIds((prev) => prev.filter((x) => x !== id));
  };

  const handleClearAll = () => {
    setItems(removeHistoryCase());
    setSelectedIds([]);
  };

  return (
    <div className="space-y-5">
      {/* Header Row */}
      <div className="btd-card p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-lg font-bold text-ink-main flex items-center gap-2">
            <HistoryIcon size={20} className="text-brand-green-deep" />
            Lịch sử phiên &amp; So sánh ca MRI
          </h1>
          <p className="text-xs text-ink-muted mt-1">
            Lưu trữ cục bộ trên trình duyệt (<code className="font-mono-num">localStorage</code>) — chọn tối đa <strong>2 ca</strong> để đối chiếu song song chỉ số &amp; mặt nạ.
          </p>
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Tìm tên tệp, nhãn, preset…"
            className="btd-input w-56 py-1.5 text-xs"
          />
          {items.length > 0 && (
            <button type="button" onClick={handleClearAll} className="btd-btn-secondary py-1.5 text-xs">
              <TrashIcon size={13} />
              Xóa toàn bộ
            </button>
          )}
        </div>
      </div>

      {/* Side-by-Side Comparison Card */}
      {(compareA || compareB) && (
        <section className="btd-card p-5">
          <div className="flex items-center justify-between gap-2 mb-3">
            <h2 className="text-sm font-bold text-ink-main">So sánh đối chiếu trực tiếp</h2>
            <button
              type="button"
              onClick={() => setSelectedIds([])}
              className="btd-btn-tertiary"
            >
              Bỏ chọn
            </button>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {[compareA, compareB].map((c, idx) =>
              c ? (
                <div key={c.id} className="rounded-panel border border-line-soft bg-brand-cream-tint p-3.5 flex gap-3.5">
                  <div className="w-28 h-28 rounded-xl overflow-hidden bg-well border border-line-soft shrink-0">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={c.overlay_thumb_data_url || c.original_thumb_data_url}
                      alt={c.filename}
                      className="w-full h-full object-contain"
                    />
                  </div>
                  <div className="min-w-0 flex-1 space-y-1.5 text-xs">
                    <div className="font-mono-num text-[10px] font-bold text-brand-green-deep">
                      CA #{idx + 1} · {c.preset_name}
                    </div>
                    <div className="font-bold text-ink-main truncate">{c.filename}</div>
                    <div className="flex items-center gap-2 flex-wrap">
                      <span
                        className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-bold ${
                          c.has_tumor && !c.early_exit
                            ? "bg-brand-pink text-brand-rose-deep border border-brand-rose"
                            : "bg-brand-green text-ink-main"
                        }`}
                      >
                        {c.pred_label} · {(c.confidence_prob * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-1.5 text-[11px] font-mono-num pt-1">
                      <div>Area: <strong>{c.area_px.toLocaleString()} px</strong></div>
                      <div>Slice: <strong>{c.slice_area_pct.toFixed(2)}%</strong></div>
                      <div>
                        mm²:{" "}
                        <strong>
                          {c.is_calibrated && c.area_mm2 !== null ? `${c.area_mm2.toFixed(1)}` : "N/A"}
                        </strong>
                      </div>
                      <div>Latency: <strong>{c.latency_ms.toFixed(0)} ms</strong></div>
                    </div>
                  </div>
                </div>
              ) : (
                <div key={idx} className="rounded-panel border border-dashed border-line-strong bg-brand-cream-tint p-6 flex items-center justify-center text-xs text-ink-muted">
                  Chọn thêm 1 ca trong bảng bên dưới để so sánh
                </div>
              )
            )}
          </div>
        </section>
      )}

      {/* History Table */}
      <section className="btd-card overflow-hidden">
        {filtered.length === 0 ? (
          <div className="p-10 text-center space-y-3">
            <p className="text-sm font-semibold text-ink-main">
              {items.length === 0 ? "Chưa có ca phân tích nào trong phiên này" : "Không tìm thấy kết quả phù hợp"}
            </p>
            <p className="text-xs text-ink-muted">
              Mỗi lần chạy phân tích ở Workspace, kết quả sẽ tự động lưu tại đây để tra cứu và so sánh.
            </p>
            <Link href="/" className="btd-btn-primary inline-flex text-xs py-2 px-4">
              Quay lại Workspace
            </Link>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-brand-cream-tint border-b border-line-soft text-[11px] uppercase tracking-wider text-ink-muted">
                <tr>
                  <th className="px-4 py-3">Chọn</th>
                  <th className="px-4 py-3">Ảnh</th>
                  <th className="px-4 py-3">Tệp MRI</th>
                  <th className="px-4 py-3">Kết quả</th>
                  <th className="px-4 py-3">Xác suất</th>
                  <th className="px-4 py-3">Diện tích</th>
                  <th className="px-4 py-3">Preset</th>
                  <th className="px-4 py-3">Độ trễ</th>
                  <th className="px-4 py-3 text-right">Thao tác</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line-soft/70">
                {filtered.map((item) => {
                  const isSel = selectedIds.includes(item.id);
                  const isTumor = item.has_tumor && !item.early_exit;
                  return (
                    <tr
                      key={item.id}
                      onClick={() => toggleSelect(item.id)}
                      className={`cursor-pointer transition-colors ${
                        isSel ? "bg-brand-green-soft/75" : "hover:bg-brand-cream/60"
                      }`}
                    >
                      <td className="px-4 py-2.5">
                        <input
                          type="checkbox"
                          checked={isSel}
                          onChange={() => toggleSelect(item.id)}
                          onClick={(e) => e.stopPropagation()}
                          className="accent-[#63A844]"
                        />
                      </td>
                      <td className="px-4 py-2.5">
                        <div className="w-11 h-11 rounded-lg bg-well overflow-hidden border border-line-soft">
                          {/* eslint-disable-next-line @next/next/no-img-element */}
                          <img
                            src={item.overlay_thumb_data_url || item.original_thumb_data_url}
                            alt={item.filename}
                            className="w-full h-full object-contain"
                          />
                        </div>
                      </td>
                      <td className="px-4 py-2.5">
                        <div className="font-semibold text-ink-main max-w-[200px] truncate">{item.filename}</div>
                        <div className="text-[10px] font-mono-num text-ink-muted">{item.dimensions_label}</div>
                      </td>
                      <td className="px-4 py-2.5">
                        <span
                          className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
                            isTumor
                              ? "bg-brand-pink border border-brand-rose text-brand-rose-deep"
                              : "bg-brand-green border border-[#8BC96D] text-ink-main"
                          }`}
                        >
                          {isTumor ? <AlertTriangleIcon size={11} /> : <CheckCircleIcon size={11} />}
                          {item.pred_label}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 font-mono-num font-semibold">
                        {(item.confidence_prob * 100).toFixed(2)}%
                      </td>
                      <td className="px-4 py-2.5 font-mono-num">
                        <div className="font-semibold">{item.area_px.toLocaleString()} px</div>
                        <div className="text-[10px] text-ink-muted">
                          {item.is_calibrated && item.area_mm2 !== null
                            ? `${item.area_mm2.toFixed(1)} mm²`
                            : "Chưa hiệu chuẩn"}
                        </div>
                      </td>
                      <td className="px-4 py-2.5 font-mono-num text-[11px]">{item.preset_name}</td>
                      <td className="px-4 py-2.5 font-mono-num">{item.latency_ms.toFixed(0)} ms</td>
                      <td className="px-4 py-2.5 text-right">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            handleDelete(item.id);
                          }}
                          className="p-1.5 rounded-lg text-ink-muted hover:bg-brand-pink hover:text-brand-rose-deep transition-colors"
                          title="Xóa ca này"
                        >
                          <TrashIcon size={14} />
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import { CpuIcon, HistoryIcon, ScanIcon, ShieldIcon } from "./Icons";

const NAV_ITEMS = [
  { href: "/", label: "Workspace", shortLabel: "Studio", icon: ScanIcon },
  { href: "/history", label: "Lịch sử & So sánh", shortLabel: "Lịch sử", icon: HistoryIcon },
  { href: "/models", label: "Mô hình & Preset", shortLabel: "Mô hình", icon: CpuIcon },
];

export function AppShell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const isWorkspace = pathname === "/";

  return (
    <div
      className={
        isWorkspace
          ? "min-h-screen lg:h-screen lg:overflow-hidden flex flex-col bg-brand-cream text-ink-main"
          : "min-h-screen flex flex-col bg-brand-cream text-ink-main"
      }
    >
      {/* Minimal Pastel Top Bar matching page background (#F0FFDF) */}
      <header className="shrink-0 bg-brand-cream px-3 sm:px-5 h-16 flex items-center justify-between gap-3 z-30">
        {/* Left Brand Mark: Mẫu 2 Brain & Neural Sparkle A.I + Alive Idiots */}
        <Link href="/" className="flex items-center gap-2.5 group shrink-0">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src="/logo-ai.png"
            alt="A.I — Alive Idiots Logo"
            className="h-12 w-auto object-contain transition-transform duration-150 group-hover:scale-105 select-none"
          />
          <span className="leading-tight hidden sm:block">
            <span className="block text-sm font-black tracking-tight text-ink-main">
              A<span className="text-brand-rose-deep">.</span>I
            </span>
            <span className="block text-[10px] font-semibold tracking-wide text-ink-muted">
              Alive Idiots
            </span>
          </span>
        </Link>

        {/* Center Sliding Pill Bar: White Active Tab (#FFFFFF) */}
        <nav
          className="flex items-center gap-1 bg-[#E4F4D7] border border-line-soft rounded-full p-1"
          aria-label="Primary navigation"
        >
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                aria-current={active ? "page" : undefined}
                className={`inline-flex items-center gap-1.5 px-3 sm:px-4 py-1.5 rounded-full text-xs transition-all duration-150 whitespace-nowrap ${
                  active
                    ? "bg-white text-ink-main font-bold shadow-sm"
                    : "text-ink-body font-semibold hover:text-ink-main hover:bg-white/60"
                }`}
              >
                <Icon size={14} className={active ? "text-brand-green-deep" : ""} />
                <span className="hidden md:inline">{item.label}</span>
                <span className="md:hidden">{item.shortLabel}</span>
              </Link>
            );
          })}
        </nav>

        {/* Right spacer to keep the sliding pill balanced on desktop */}
        <div className="hidden sm:block w-[112px] shrink-0" aria-hidden="true" />
      </header>

      {/* Main Content Area */}
      <main
        className={
          isWorkspace
            ? "flex-1 min-h-0 flex flex-col"
            : "flex-1 w-full max-w-[1440px] mx-auto px-4 sm:px-6 py-5"
        }
      >
        {children}
      </main>

      {/* Compact Footer Disclaimer */}
      <footer className="shrink-0 bg-brand-cream border-t border-line-soft/70 px-4 py-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-ink-muted">
        <span className="inline-flex items-center gap-1.5 min-w-0">
          <ShieldIcon size={12} className="text-brand-rose-deep" />
          <span className="truncate">
            Chỉ phục vụ nghiên cứu học thuật &amp; hỗ trợ khoanh vùng sơ bộ MRI 2D — <strong className="text-brand-rose-deep">KHÔNG thay thế chẩn đoán bác sĩ.</strong>
          </span>
        </span>
        <span className="hidden sm:inline font-mono-num text-[10px]">
          Auto-Only · Next.js + FastAPI · ViT-LoRA + MedSAM-LoRA
        </span>
      </footer>
    </div>
  );
}

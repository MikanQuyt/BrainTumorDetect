import type { Metadata } from "next";
import { AppShell } from "@/components/AppShell";
import "./globals.css";

export const metadata: Metadata = {
  title: "BrainTumorDetect Studio — MRI Segmentation Workbench",
  description:
    "Interactive 3-tab Medical AI Research Studio powered by ViT-LoRA, Auto-Prompt LayerCAM, and MedSAM-LoRA.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="vi">
      <body>
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}

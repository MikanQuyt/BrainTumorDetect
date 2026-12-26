"""Unit tests verifying Week 8 scientific deliverables, Q&A Defense Bank, report fixes & cross-check audit."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TUAN8_DIR = REPO_ROOT / "reports" / "tuan8"
CROSSCHECK_SCRIPT = REPO_ROOT / "eval" / "audit_week8_final_crosscheck.py"

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _iter_local_links(md_path: Path) -> list[tuple[str, Path]]:
    text = md_path.read_text(encoding="utf-8-sig")
    # Strip fenced code blocks so sample snippets aren't parsed as markdown links
    cleaned = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    out: list[tuple[str, Path]] = []
    for raw_target in LINK_RE.findall(cleaned):
        target = raw_target.strip().strip("<>").split()[0]
        if not target or target.startswith(("#", "http://", "https://", "mailto:", "file://")):
            continue
        rel = target.split("#", 1)[0]
        if not rel:
            continue
        out.append((raw_target, (md_path.parent / rel).resolve()))
    return out


class TestWeek8ScientificDeliverables(unittest.TestCase):
    def _require_tuan8_dir(self) -> None:
        if not TUAN8_DIR.is_dir():
            self.skipTest("reports/tuan8/ không đi kèm bản clone công khai (giữ cục bộ theo cấu hình nhóm).")

    def test_required_scientific_reports_exist(self):
        self._require_tuan8_dir()
        for name in ("QA_DEFENSE_BANK.md", "SCIENTIFIC_AND_METHODOLOGY_AUDIT.md"):
            path = TUAN8_DIR / name
            self.assertTrue(path.is_file(), f"Thiếu tệp bắt buộc Tuần 8: {path}")
            self.assertGreater(path.stat().st_size, 2000, f"Tệp Tuần 8 quá ngắn: {path}")

    def test_qa_defense_bank_has_15_questions_split_5_each(self):
        self._require_tuan8_dir()
        qa_path = TUAN8_DIR / "QA_DEFENSE_BANK.md"
        text = qa_path.read_text(encoding="utf-8-sig")

        huy_qs = re.findall(r"^###\s+Câu\s+\d+\s+\(Huy\):", text, flags=re.MULTILINE)
        bao_qs = re.findall(r"^###\s+Câu\s+\d+\s+\(Bảo\):", text, flags=re.MULTILINE)
        hai_qs = re.findall(r"^###\s+Câu\s+\d+\s+\(Hải\):", text, flags=re.MULTILINE)
        all_qs = re.findall(r"^###\s+Câu\s+(\d+)\s+\((Huy|Bảo|Hải)\):", text, flags=re.MULTILINE)

        self.assertEqual(len(huy_qs), 5, f"Kỳ vọng 5 câu cho Huy, thấy {len(huy_qs)}")
        self.assertEqual(len(bao_qs), 5, f"Kỳ vọng 5 câu cho Bảo, thấy {len(bao_qs)}")
        self.assertEqual(len(hai_qs), 5, f"Kỳ vọng 5 câu cho Hải, thấy {len(hai_qs)}")
        self.assertEqual([int(n) for n, _ in all_qs], list(range(1, 16)))

        # Verify key verified metrics & technical caveats appear in the Q&A bank
        for token in (
            "0,9053",
            "0,9418",
            "0,0375",
            "80,00%",
            "ViT-Tiny",
            "BinaryFocalLoss",
            "VerticalFlip",
            "Sagittal",
            "keep_largest_only",
        ):
            self.assertIn(token, text, f"QA_DEFENSE_BANK.md thiếu nội dung kiểm chứng bắt buộc: {token}")

    def test_clinical_decision_support_disclaimer_present(self):
        required_files = [
            REPO_ROOT / "reports" / "tuan2" / "brisc2025" / "BRISC2025_Experiments.md",
            REPO_ROOT / "reports" / "tuan2" / "unsupervised_ml_baselines" / "BAO_CAO_PCA_TSNE_KMEANS_SVM_RF.md",
        ]
        if TUAN8_DIR.is_dir():
            required_files.extend(
                [
                    TUAN8_DIR / "QA_DEFENSE_BANK.md",
                    TUAN8_DIR / "SCIENTIFIC_AND_METHODOLOGY_AUDIT.md",
                ]
            )
        for path in required_files:
            text = path.read_text(encoding="utf-8-sig")
            self.assertIn(
                "Clinical Decision-Support Disclaimer",
                text,
                f"Thiếu tuyên bố giới hạn ứng dụng y khoa trong {path}",
            )

    def test_week1_and_week2_scientific_fixes_preserved(self):
        t1 = (REPO_ROOT / "reports" / "tuan1" / "eda_ds1_ds2" / "BAO_CAO_TUAN1.md").read_text(encoding="utf-8-sig")
        self.assertIn("thresh = 45", t1)
        self.assertIn("crop_with_mask", t1)
        self.assertNotIn("ước lượng mức nền từ bốn góc", t1)

        brisc = (REPO_ROOT / "reports" / "tuan2" / "brisc2025" / "BRISC2025_Experiments.md").read_text(encoding="utf-8-sig")
        self.assertIn(r"\max\!\left(\text{P}_{95}", brisc)
        self.assertNotIn("Nhãn Chẩn Đoán", brisc)
        self.assertNotIn("Vượt ngưỡng chuẩn lâm sàng", brisc)
        self.assertNotIn("Đạt chuẩn lâm sàng", brisc)

        ml_cmp = (
            REPO_ROOT / "reports" / "tuan2" / "unsupervised_ml_baselines" / "BAO_CAO_PCA_TSNE_KMEANS_SVM_RF.md"
        ).read_text(encoding="utf-8-sig")
        self.assertIn("Confounding Disclosure", ml_cmp)
        self.assertIn("vit_tiny_patch16_224", ml_cmp)
        self.assertNotIn("mục tiêu lâm sàng `> 95%`", ml_cmp)

    def test_all_week8_markdown_links_resolve_and_no_placeholders(self):
        self._require_tuan8_dir()
        md_files = sorted(TUAN8_DIR.glob("*.md"))
        self.assertGreaterEqual(len(md_files), 2)
        broken: list[str] = []
        placeholders: list[str] = []
        for md in md_files:
            text = md.read_text(encoding="utf-8-sig")
            if "*(tự động điền" in text:
                placeholders.append(md.name)
            for raw_target, resolved in _iter_local_links(md):
                if not resolved.exists():
                    broken.append(f"{md.name} -> {raw_target} ({resolved})")
        self.assertEqual(placeholders, [], f"Phát hiện placeholder chưa điền: {placeholders}")
        self.assertEqual(broken, [], f"Phát hiện liên kết markdown hỏng: {broken}")

    def test_full_week8_package_and_crosscheck_audit(self):
        if not CROSSCHECK_SCRIPT.is_file():
            self.skipTest("eval/audit_week8_final_crosscheck.py chưa được tạo (đang chờ plan-auditor hoàn tất).")

        if TUAN8_DIR.is_dir():
            expected_tuan8_docs = (
                "QA_DEFENSE_BANK.md",
                "SCIENTIFIC_AND_METHODOLOGY_AUDIT.md",
                "MOCK_DEFENSE_RUNBOOK.md",
                "DANH_GIA_THANH_VIEN.md",
                "CHECKPOINT_AND_REPRODUCIBILITY_GUIDE.md",
            )
            for name in expected_tuan8_docs:
                path = TUAN8_DIR / name
                self.assertTrue(path.is_file(), f"Thiếu sản phẩm Tuần 8 bắt buộc: {path}")

        # Verify no placeholder left in Week 3 Bao report either
        w3_bao = (REPO_ROOT / "reports" / "tuan3" / "vit_lora_bao" / "BAO_CAO_TUAN3.md").read_text(encoding="utf-8-sig")
        self.assertNotIn("*(tự động điền", w3_bao)

        # Invoke eval/audit_week8_final_crosscheck.py into an isolated temp dir (side-effect free)
        with tempfile.TemporaryDirectory(prefix="week8_crosscheck_") as tmp:
            proc = subprocess.run(
                [sys.executable, "-m", "eval.audit_week8_final_crosscheck", "--out-dir", tmp, "--strict"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            tmp_dir = Path(tmp)
            out_json = tmp_dir / "week8_crosscheck_audit.json"
            out_md = tmp_dir / "BAO_CAO_KIEM_TRA_CHEO_TUAN8.md"
            self.assertEqual(
                proc.returncode,
                0,
                f"audit_week8_final_crosscheck --strict thất bại (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertTrue(out_json.is_file(), "audit_week8_final_crosscheck không sinh week8_crosscheck_audit.json")
            self.assertTrue(out_md.is_file(), "audit_week8_final_crosscheck không sinh BAO_CAO_KIEM_TRA_CHEO_TUAN8.md")

            audit_json = json.loads(out_json.read_text(encoding="utf-8-sig"))
            self.assertEqual(audit_json.get("overall_status"), "PASS")
            self.assertEqual(int(audit_json["recalculation_summary"]["failed"]), 0)
            self.assertEqual(int(audit_json["markdown_link_audit"]["broken_count"]), 0)
            self.assertEqual(int(audit_json["placeholder_audit"]["placeholder_hits"]), 0)
            self.assertEqual(audit_json["clinical_disclaimer_audit"]["status"], "PASS")
            self.assertEqual(audit_json["public_doc_hygiene_audit"]["status"], "PASS")

        # If persisted report exists in reports/tuan8/, verify it is valid & passing
        persisted_json = TUAN8_DIR / "week8_crosscheck_audit.json"
        if persisted_json.is_file():
            persisted = json.loads(persisted_json.read_text(encoding="utf-8-sig"))
            self.assertEqual(int(persisted["recalculation_summary"]["failed"]), 0)


if __name__ == "__main__":
    unittest.main()

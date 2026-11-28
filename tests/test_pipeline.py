"""Comprehensive unit, edge-case, contamination, and restart-safety tests."""

from __future__ import annotations

import gzip
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from pipeline.config import PipelineConfig
from pipeline.contamination import EvalItem, check_contamination
from pipeline.langid import detect_language
from pipeline.normalizer import normalize_for_comparison, normalize_text
from pipeline.pii import is_valid_verhoeff, redact_pii
from pipeline.quality import evaluate_quality
from pipeline.runner import run_pipeline


class TestNormalizerAndLangId(unittest.TestCase):
    def test_nukta_and_zero_width_normalization(self) -> None:
        a = "क\u093cलम\u200b और फ\u093cर्क\u00a0\u00a0होता है।"
        b = "क़लम और फ़र्क होता है।"
        self.assertEqual(normalize_text(a), normalize_text(b))

    def test_langid_labels(self) -> None:
        cfg = PipelineConfig()
        self.assertEqual(detect_language("यह हिंदी वाक्य है जिसमें Python भी है।", cfg), "hi")
        self.assertEqual(
            detect_language("Yaar aaj weather bahut achha hai, chalo chai peene chalte hain", cfg),
            "hi-Latn",
        )
        self.assertEqual(
            detect_language("This is an English paragraph about distributed systems and storage.", cfg),
            "en",
        )
        self.assertEqual(detect_language("வணக்கம் நண்பர்களே", cfg), "other")


class TestQualityFilters(unittest.TestCase):
    def test_preserves_proverb_poem_and_digit_table(self) -> None:
        cfg = PipelineConfig()
        self.assertTrue(evaluate_quality("अति सर्वत्र वर्जयेत", cfg)[0])
        self.assertTrue(evaluate_quality("रहिमन पानी राखिए,\nबिन पानी सब सून।", cfg)[0])
        table = "Year\tUsers\tRevenue\n2022\t12000\t450000\n2023\t18500\t710000"
        self.assertTrue(evaluate_quality(table, cfg)[0])

    def test_rejects_html_mojibake_boilerplate_spam(self) -> None:
        cfg = PipelineConfig()
        self.assertFalse(
            evaluate_quality("<html><body><div>hi</div><script>x()</script></body></html>", cfg)[0]
        )
        self.assertFalse(
            evaluate_quality("à¤¹à¤¿à¤‚à¤¦à¥€ à¤¸à¤¾à¤¹à¤¿à¤¤à¥\x8dà¤¯", cfg)[0]
        )
        self.assertFalse(
            evaluate_quality("Accept all cookies. Privacy Policy. Terms of Service.", cfg)[0]
        )
        self.assertFalse(evaluate_quality("haaaaaaaaaaaaaaaa spam", cfg)[0])


class TestPiiRedaction(unittest.TestCase):
    def test_verhoeff_aadhaar_and_non_pii_numbers(self) -> None:
        # 4991 1824 5851 is Verhoeff-valid; 4991 1824 5852 and 999999999999 are invalid
        self.assertTrue(is_valid_verhoeff("499118245851"))
        self.assertFalse(is_valid_verhoeff("499118245852"))
        self.assertFalse(is_valid_verhoeff("999999999999"))

        sample = (
            "Call +91 98765 43210 or mail user@example.com. "
            "Aadhaar: 4991 1824 5851, Fake12: 999999999999, PAN: ABCDE1234F, Year: 2024, Price: 1499.50."
        )
        redacted, counts = redact_pii(sample)
        self.assertIn("<PHONE>", redacted)
        self.assertIn("<EMAIL>", redacted)
        self.assertIn("<AADHAAR>", redacted)
        self.assertIn("<PAN>", redacted)
        self.assertIn("999999999999", redacted)
        self.assertIn("2024", redacted)
        self.assertIn("1499.50", redacted)
        self.assertEqual(counts, {"email": 1, "aadhaar": 1, "pan": 1, "phone": 1})


class TestContamination(unittest.TestCase):
    def test_exact_norm_near_and_cross_script_leaks(self) -> None:
        cfg = PipelineConfig()
        eval_items = [
            EvalItem(
                eval_id="ev1",
                text="आज मौसम बहुत सुहावना है और हम सब बाहर घूमने जा रहे हैं।",
                lang="hi",
                source="eval",
            ),
            EvalItem(
                eval_id="ev2",
                text="kal sham ko sab dost milkar cricket khelne maidan mein jayenge",
                lang="hi-Latn",
                source="eval",
            ),
        ]
        clean_docs = [
            # exact leak
            {"id": "t1", "text": "आज मौसम बहुत सुहावना है और हम सब बाहर घूमने जा रहे हैं।", "lang": "hi", "source": "s"},
            # cross-script leak (Devanagari ev1 written in Latin script)
            {"id": "t2", "text": "aaj mausam bahut suhavna hai aur hum sab bahar ghumne ja rahe hain", "lang": "hi-Latn", "source": "s"},
            # near-copy of ev2
            {"id": "t3", "text": "kal sham ko sab dost milkar cricket khelne maidan mein zaroor jayenge", "lang": "hi-Latn", "source": "s"},
            # clean non-leaking doc
            {"id": "t4", "text": "यह एक बिल्कुल अलग और नया दस्तावेज़ है जिसका परीक्षा से कोई संबंध नहीं है।", "lang": "hi", "source": "s"},
        ]
        rows, leaks, _ = check_contamination(clean_docs, eval_items, cfg)
        self.assertIn("t1", leaks)
        self.assertEqual(leaks["t1"][1], "exact")
        self.assertIn("t2", leaks)
        self.assertEqual(leaks["t2"][1], "transliterated_hi_to_latn")
        self.assertIn("t3", leaks)
        self.assertEqual(leaks["t3"][1], "near_copy")
        self.assertNotIn("t4", leaks)
        self.assertEqual(len(rows), 2)


class TestEndToEndAndRestartSafety(unittest.TestCase):
    def test_messy_fixture_and_restart_equivalence(self) -> None:
        fixture_dir = Path(__file__).resolve().parent / "fixtures"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            raw_dir.mkdir()
            shutil.copy(fixture_dir / "messy_sample.jsonl", raw_dir / "messy_sample.jsonl")

            eval_path = tmp_path / "eval.jsonl"
            eval_path.write_text(
                json.dumps(
                    {
                        "eval_id": "ev_leak",
                        "text": "aaj weather bahut achha hai chalo chai peene chalte hain",
                        "lang": "hi-Latn",
                        "source": "eval",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            cfg = PipelineConfig(checkpoint_interval=4, shard_size=5, seed=42)

            # 1. Uninterrupted run
            out_full = tmp_path / "out_full"
            m_full = run_pipeline(raw_dir, out_full, cfg, eval_file=eval_path)

            # 2. Interrupted run after 1 chunk, then restarted
            out_resume = tmp_path / "out_resume"
            with self.assertRaises(KeyboardInterrupt):
                run_pipeline(raw_dir, out_resume, cfg, eval_file=eval_path, stop_after_chunks=1)

            m_resume = run_pipeline(raw_dir, out_resume, cfg, eval_file=eval_path)

            # Verify exact equivalence
            self.assertEqual(m_full["counts"], m_resume["counts"])
            self.assertEqual(
                (out_full / "ledger.jsonl").read_text(encoding="utf-8"),
                (out_resume / "ledger.jsonl").read_text(encoding="utf-8"),
            )
            self.assertEqual(
                (out_full / "contamination.jsonl").read_text(encoding="utf-8"),
                (out_resume / "contamination.jsonl").read_text(encoding="utf-8"),
            )

            def read_clean(d: Path) -> list[dict]:
                rows: list[dict] = []
                for p in sorted((d / "clean").glob("part-*.jsonl.gz")):
                    with gzip.open(p, "rt", encoding="utf-8") as f:
                        rows.extend(json.loads(ln) for ln in f if ln.strip())
                return rows

            self.assertEqual(read_clean(out_full), read_clean(out_resume))

            # Verify expected skips/drops/redactions on messy_sample.jsonl
            self.assertEqual(m_full["reader"]["skipped_malformed"], 1)
            ledger_rows = [
                json.loads(ln)
                for ln in (out_full / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(ledger_rows), m_full["counts"]["total_input_docs"])
            reasons = {r["reason"] for r in ledger_rows}
            self.assertIn("exact_duplicate", reasons)
            self.assertTrue({"html_markup", "html_script_or_style"} & reasons)
            self.assertIn("mojibake_latin1_utf8", reasons)
            self.assertIn("web_boilerplate", reasons)

            # Verify proverb & digit table survived
            kept_texts = "\n".join(r["text"] for r in read_clean(out_full))
            self.assertIn("अति सर्वत्र वर्जयेत", kept_texts)
            self.assertIn("1407563842", kept_texts)
            self.assertIn("<AADHAAR>", kept_texts)
            self.assertIn("999999999999", kept_texts)


if __name__ == "__main__":
    unittest.main()

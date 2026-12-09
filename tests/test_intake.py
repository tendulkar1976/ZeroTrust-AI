"""Tests for Milestone 1 TXT upload validation."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from zeroai.intake import validate_txt_file, validate_txt_upload
from zeroai.settings_adapter import IntakeLimits, MissingConfigurationError

PRD_LIMITS = IntakeLimits(
    max_upload_bytes=2 * 1024 * 1024,  # 2 MB
    max_extracted_chars=50_000,
    scan_excerpt_chars=8_000,
)


class TxtUploadValidationTests(unittest.TestCase):
    def test_accepts_valid_utf8_txt_and_bounds_excerpt(self) -> None:
        content = ("Case note line with unicode — résumé.\n" * 400).strip()
        result = validate_txt_upload(
            content.encode("utf-8"),
            "case_note.txt",
            limits=PRD_LIMITS,
        )
        self.assertTrue(result.ok)
        self.assertIsNone(result.error)
        self.assertEqual(result.filename, "case_note.txt")
        self.assertEqual(result.char_count, len(content))
        self.assertEqual(len(result.scan_excerpt or ""), PRD_LIMITS.scan_excerpt_chars)
        self.assertTrue(result.excerpt_truncated)

    def test_accepts_utf8_with_bom_and_strips_bom(self) -> None:
        raw = b"\xef\xbb\xbfHello UTF-8 BOM note."
        result = validate_txt_upload(raw, "bom_note.txt", limits=PRD_LIMITS)
        self.assertTrue(result.ok)
        self.assertEqual(result.text, "Hello UTF-8 BOM note.")
        self.assertFalse(result.excerpt_truncated)

    def test_rejects_empty_and_whitespace_only_files(self) -> None:
        empty = validate_txt_upload(b"", "empty.txt", limits=PRD_LIMITS)
        self.assertFalse(empty.ok)
        self.assertIn("empty", (empty.error or "").lower())

        ws = validate_txt_upload(b"   \r\n\t  ", "blank.txt", limits=PRD_LIMITS)
        self.assertFalse(ws.ok)
        self.assertIn("no readable text", (ws.error or "").lower())

    def test_rejects_non_txt_extensions_and_missing_filename(self) -> None:
        bad_ext = validate_txt_upload(b"valid text", "report.pdf", limits=PRD_LIMITS)
        self.assertFalse(bad_ext.ok)
        self.assertIn(".txt", bad_ext.error or "")

        no_name = validate_txt_upload(b"valid text", "", limits=PRD_LIMITS)
        self.assertFalse(no_name.ok)
        self.assertIn("filename", (no_name.error or "").lower())

    def test_rejects_invalid_utf8_and_nul_bytes(self) -> None:
        invalid_utf8 = validate_txt_upload(
            b"\xff\xfe\x00\x00not utf8", "corrupt.txt", limits=PRD_LIMITS
        )
        self.assertFalse(invalid_utf8.ok)
        self.assertIn("utf-8", (invalid_utf8.error or "").lower())

        nul_bytes = validate_txt_upload(
            b"abc\x00def", "binary_disguised.txt", limits=PRD_LIMITS
        )
        self.assertFalse(nul_bytes.ok)
        self.assertIn("nul", (nul_bytes.error or "").lower())

    def test_rejects_oversized_bytes_and_shows_applied_limit(self) -> None:
        oversized = b"a" * (PRD_LIMITS.max_upload_bytes + 1)
        result = validate_txt_upload(oversized, "too_big.txt", limits=PRD_LIMITS)
        self.assertFalse(result.ok)
        self.assertEqual(result.applied_limit, PRD_LIMITS.max_upload_bytes)
        self.assertIn(f"{PRD_LIMITS.max_upload_bytes:,}", result.error or "")

    def test_rejects_oversized_extracted_chars_and_shows_applied_limit(self) -> None:
        # 50,001 ASCII bytes is well under 2 MB but exceeds 50,000 characters.
        too_many_chars = ("x" * (PRD_LIMITS.max_extracted_chars + 1)).encode("utf-8")
        result = validate_txt_upload(too_many_chars, "too_long.txt", limits=PRD_LIMITS)
        self.assertFalse(result.ok)
        self.assertEqual(result.applied_limit, PRD_LIMITS.max_extracted_chars)
        self.assertIn(f"{PRD_LIMITS.max_extracted_chars:,}", result.error or "")

    def test_loads_limits_from_shared_settings_when_present(self) -> None:
        fake_settings = types.ModuleType("settings")
        fake_settings.max_upload_bytes = PRD_LIMITS.max_upload_bytes
        fake_settings.max_extracted_chars = PRD_LIMITS.max_extracted_chars
        fake_settings.scan_excerpt_chars = PRD_LIMITS.scan_excerpt_chars

        with patch.dict(sys.modules, {"settings": fake_settings}):
            result = validate_txt_upload(b"Shared config test", "shared.txt")
        self.assertTrue(result.ok)
        self.assertEqual(result.text, "Shared config test")

    def test_missing_shared_settings_fails_safely(self) -> None:
        with self.assertRaises(MissingConfigurationError) as ctx:
            validate_txt_upload(b"Hello", "note.txt")
        self.assertIn("settings", str(ctx.exception))

    def test_does_not_import_boto3_during_validation(self) -> None:
        with patch.dict(sys.modules, {"boto3": None}):
            result = validate_txt_upload(b"Offline check", "note.txt", limits=PRD_LIMITS)
        self.assertTrue(result.ok)

    def test_validate_txt_file_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            valid_path = Path(tmpdir) / "sample.txt"
            valid_path.write_text("Disk validation sample.", encoding="utf-8")
            ok_res = validate_txt_file(valid_path, limits=PRD_LIMITS)
            self.assertTrue(ok_res.ok)
            self.assertEqual(ok_res.text, "Disk validation sample.")

            big_path = Path(tmpdir) / "oversized.txt"
            big_path.write_bytes(b"z" * (PRD_LIMITS.max_upload_bytes + 5))
            big_res = validate_txt_file(big_path, limits=PRD_LIMITS)
            self.assertFalse(big_res.ok)
            self.assertEqual(big_res.applied_limit, PRD_LIMITS.max_upload_bytes)


if __name__ == "__main__":
    unittest.main()

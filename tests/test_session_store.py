"""Tests for atomic session storage, manifest format, and cleanup."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from zeroai.intake import validate_txt_upload
from zeroai.scan import scan_document_content
from zeroai.session_store import SessionLifecycleManager, SessionWorkspace
from zeroai.settings_adapter import BedrockConfig, IntakeLimits

LIMITS = IntakeLimits(2 * 1024 * 1024, 50_000, 8_000)


class _DummyMcpClient:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> bool:
        self.closed = True
        return True


class _OfflineBedrock:
    def converse(self, **kwargs: object) -> dict[str, object]:
        raise RuntimeError("offline")


class SessionStoreTests(unittest.TestCase):
    def test_atomic_write_and_cleanup_removes_session_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ws = SessionWorkspace(root, "principal_alpha")
            self.assertTrue(ws.session_id.startswith("sess_"))
            self.assertNotIn("principal_alpha", ws.session_id)
            self.assertTrue(ws.manifest_path.is_file())

            val = validate_txt_upload(b"Sample case note body.", "alpha.txt", limits=LIMITS)
            report = scan_document_content(
                val,
                bedrock_config=BedrockConfig("test-region", "test-model"),
                bedrock_client=_OfflineBedrock(),
            )
            stored = ws.save_document_and_scan(val, report)
            self.assertTrue(stored.doc_id.startswith("doc_"))
            self.assertNotIn("alpha", stored.doc_id)
            self.assertTrue(stored.text_path.is_file())
            self.assertTrue(stored.scan_path.is_file())

            manifest = json.loads(ws.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["manifest_version"], 1)
            self.assertEqual(manifest["principal_id"], "principal_alpha")
            self.assertEqual(manifest["active_doc_id"], stored.doc_id)
            self.assertIn(stored.doc_id, manifest["documents"])

            session_dir = ws.session_dir
            ws.cleanup()
            self.assertFalse(session_dir.exists())
            with self.assertRaises(RuntimeError):
                ws.save_document_and_scan(val, report)

    def test_identity_switch_closes_mcp_client_and_cleans_old_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = SessionLifecycleManager(Path(tmpdir))
            ws1 = mgr.start_or_switch_identity("principal_one")
            dummy_mcp = _DummyMcpClient()
            mgr.attach_mcp_client(dummy_mcp)
            old_dir = ws1.session_dir
            self.assertTrue(old_dir.exists())

            ws2 = mgr.start_or_switch_identity("principal_two")
            self.assertTrue(dummy_mcp.closed)
            self.assertFalse(old_dir.exists())
            self.assertNotEqual(ws1.session_id, ws2.session_id)
            self.assertTrue(ws2.session_dir.exists())

            mgr.close()
            self.assertFalse(ws2.session_dir.exists())


if __name__ == "__main__":
    unittest.main()

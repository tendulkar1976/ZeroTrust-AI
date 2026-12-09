"""Runtime session and document storage with atomic writes and cleanup.

Generates opaque session and document IDs, persists validated TXT text,
scan metadata, and the session manifest atomically under the configured
session root, and handles clean session teardown on identity change or exit.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import shutil
import tempfile
from typing import Any

from zeroai.intake import TxtValidationResult
from zeroai.scan import EffectiveScanView, ScanReport
from zeroai.settings_adapter import _extract_value, _load_settings_object

MANIFEST_VERSION = 1


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_session_id() -> str:
    """Generate an opaque runtime session ID."""
    return f"sess_{secrets.token_hex(12)}"


def generate_doc_id() -> str:
    """Generate an opaque runtime document ID."""
    return f"doc_{secrets.token_hex(12)}"


def load_session_root() -> Path:
    """Load the configured session root directory from Member 2's shared settings."""
    settings = _load_settings_object()
    raw = _extract_value(
        settings,
        ("session_root", "SESSION_ROOT", "sessions_dir"),
        "session_root",
    )
    return Path(str(raw)).expanduser()


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(target, json.dumps(payload, indent=2, sort_keys=False) + "\n")


@dataclass(frozen=True)
class StoredDocument:
    """Metadata and paths for a validated document saved in the active session."""

    session_id: str
    doc_id: str
    principal_id: str
    filename: str
    text_path: Path
    scan_path: Path
    manifest_path: Path


class SessionWorkspace:
    """Manages files and manifest for one active user/principal session."""

    def __init__(self, session_root: Path, principal_id: str, session_id: str | None = None) -> None:
        if not principal_id or not principal_id.strip():
            raise ValueError("principal_id must be a non-empty string.")
        self.session_root = Path(session_root)
        self.principal_id = principal_id.strip()
        self.session_id = session_id or generate_session_id()
        self.session_dir = self.session_root / self.session_id
        self.manifest_path = self.session_dir / "manifest.json"
        self.created_at = _utc_now_iso()
        self._closed = False
        self._documents: dict[str, dict[str, Any]] = {}
        self._active_doc_id: str | None = None
        self._write_manifest()

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _write_manifest(self) -> None:
        manifest = {
            "manifest_version": MANIFEST_VERSION,
            "session_id": self.session_id,
            "principal_id": self.principal_id,
            "created_at": self.created_at,
            "active_doc_id": self._active_doc_id,
            "documents": dict(self._documents),
        }
        _atomic_write_json(self.manifest_path, manifest)

    def read_manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def save_document_and_scan(
        self,
        validation: TxtValidationResult,
        scan_report: ScanReport,
        *,
        effective_view: EffectiveScanView | None = None,
    ) -> StoredDocument:
        """Persist validated text, scan metadata, and updated manifest atomically."""
        if self._closed:
            raise RuntimeError("Cannot write to a closed session workspace.")
        if not validation.ok or validation.text is None:
            raise ValueError("Cannot persist an invalid or rejected upload.")

        doc_id = generate_doc_id()
        text_path = self.session_dir / "documents" / f"{doc_id}.txt"
        scan_path = self.session_dir / "scans" / f"{doc_id}.scan.json"

        effective_status = (
            effective_view.effective_verdict
            if effective_view is not None
            else scan_report.final_status
        )
        is_simulated = effective_view.is_simulated if effective_view is not None else False

        scan_payload = {
            "session_id": self.session_id,
            "doc_id": doc_id,
            "principal_id": self.principal_id,
            "filename": validation.filename,
            "byte_count": validation.byte_count,
            "char_count": validation.char_count,
            "excerpt_truncated": validation.excerpt_truncated,
            "scan": scan_report.to_dict(),
            "effective_status": effective_status,
            "is_simulated": is_simulated,
            "simulation_label": (
                effective_view.simulation_label if effective_view is not None else None
            ),
            "recorded_at": _utc_now_iso(),
        }

        _atomic_write_text(text_path, validation.text)
        _atomic_write_json(scan_path, scan_payload)

        self._active_doc_id = doc_id
        self._documents[doc_id] = {
            "doc_id": doc_id,
            "filename": validation.filename,
            "byte_count": validation.byte_count,
            "char_count": validation.char_count,
            "text_path": str(text_path),
            "scan_path": str(scan_path),
            "scan_status": scan_report.final_status,
            "effective_status": effective_status,
            "is_simulated": is_simulated,
            "updated_at": _utc_now_iso(),
        }
        self._write_manifest()

        return StoredDocument(
            session_id=self.session_id,
            doc_id=doc_id,
            principal_id=self.principal_id,
            filename=validation.filename,
            text_path=text_path,
            scan_path=scan_path,
            manifest_path=self.manifest_path,
        )

    def cleanup(self) -> None:
        """Remove all files created for this session and mark it closed."""
        if self.session_dir.exists():
            shutil.rmtree(self.session_dir)
        self._closed = True


class SessionLifecycleManager:
    """Coordinates active session files, MCP child process, and identity switches."""

    def __init__(self, session_root: Path | None = None) -> None:
        self._override_root = Path(session_root) if session_root is not None else None
        self.workspace: SessionWorkspace | None = None
        self.mcp_client: Any | None = None

    def _resolve_root(self) -> Path:
        return self._override_root if self._override_root is not None else load_session_root()

    def attach_mcp_client(self, client: Any) -> None:
        self.mcp_client = client

    def start_or_switch_identity(self, principal_id: str) -> SessionWorkspace:
        """Close any prior MCP process, clean up prior session files, and open a fresh session."""
        if self.workspace is not None and self.workspace.principal_id == principal_id and not self.workspace.is_closed:
            return self.workspace
        self.close()
        self.workspace = SessionWorkspace(self._resolve_root(), principal_id)
        return self.workspace

    def reset_for_error(self) -> None:
        """Close the active MCP process while preserving or cleaning session safely."""
        if self.mcp_client is not None:
            try:
                self.mcp_client.close()
            finally:
                self.mcp_client = None

    def close(self) -> None:
        """Close any active MCP subprocess and remove active session files."""
        if self.mcp_client is not None:
            try:
                self.mcp_client.close()
            finally:
                self.mcp_client = None
        if self.workspace is not None:
            try:
                self.workspace.cleanup()
            finally:
                self.workspace = None

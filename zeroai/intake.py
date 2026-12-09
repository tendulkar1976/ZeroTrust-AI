"""TXT upload validation for ZeroTrust AI intake (Milestone 1).

Validates uploaded ``.txt`` payloads strictly before any AWS/Bedrock call,
applying all byte and character limits from Member 2's shared configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from zeroai.settings_adapter import IntakeLimits, load_intake_limits


@dataclass(frozen=True)
class TxtValidationResult:
    """Structured result from validating an uploaded TXT document."""

    ok: bool
    filename: str
    text: str | None
    scan_excerpt: str | None
    byte_count: int
    char_count: int
    excerpt_truncated: bool
    error: str | None = None
    applied_limit: int | None = None


def _fail(
    *,
    filename: str,
    byte_count: int,
    error: str,
    applied_limit: int | None = None,
    char_count: int = 0,
) -> TxtValidationResult:
    return TxtValidationResult(
        ok=False,
        filename=filename,
        text=None,
        scan_excerpt=None,
        byte_count=byte_count,
        char_count=char_count,
        excerpt_truncated=False,
        error=error,
        applied_limit=applied_limit,
    )


def validate_txt_upload(
    raw_bytes: bytes | bytearray,
    filename: str,
    *,
    limits: IntakeLimits | None = None,
) -> TxtValidationResult:
    """Validate uploaded UTF-8 TXT bytes before any cloud or Bedrock call.

    When *limits* is omitted, limits are loaded from shared configuration via
    ``load_intake_limits()``.
    """
    active_limits = limits if limits is not None else load_intake_limits()
    clean_name = Path(filename).name if filename else ""

    if not clean_name:
        return _fail(
            filename="",
            byte_count=len(raw_bytes) if isinstance(raw_bytes, (bytes, bytearray)) else 0,
            error="Filename is required.",
        )

    suffix = Path(clean_name).suffix.lower()
    allowed = tuple(ext.lower() for ext in active_limits.allowed_extensions)
    if suffix not in allowed:
        return _fail(
            filename=clean_name,
            byte_count=len(raw_bytes) if isinstance(raw_bytes, (bytes, bytearray)) else 0,
            error=(
                f"Unsupported file type '{suffix or '(none)'}'. "
                f"Allowed extensions: {', '.join(allowed)}."
            ),
        )

    if not isinstance(raw_bytes, (bytes, bytearray)):
        return _fail(
            filename=clean_name,
            byte_count=0,
            error="Uploaded payload must be raw bytes.",
        )

    payload = bytes(raw_bytes)
    byte_count = len(payload)
    if byte_count == 0:
        return _fail(
            filename=clean_name,
            byte_count=0,
            error="Uploaded TXT file is empty (0 bytes).",
        )

    if byte_count > active_limits.max_upload_bytes:
        return _fail(
            filename=clean_name,
            byte_count=byte_count,
            applied_limit=active_limits.max_upload_bytes,
            error=(
                f"File size ({byte_count:,} bytes) exceeds the configured upload limit "
                f"of {active_limits.max_upload_bytes:,} bytes."
            ),
        )

    try:
        decoded = payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        return _fail(
            filename=clean_name,
            byte_count=byte_count,
            error=f"File is not valid UTF-8 text: {exc.reason} at byte {exc.start}.",
        )

    if decoded.startswith("\ufeff"):
        decoded = decoded[1:]

    if "\x00" in decoded:
        return _fail(
            filename=clean_name,
            byte_count=byte_count,
            error="File contains NUL binary bytes and is not valid plain text.",
        )

    if not decoded.strip():
        return _fail(
            filename=clean_name,
            byte_count=byte_count,
            error="Uploaded TXT file contains no readable text (empty or whitespace-only).",
        )

    char_count = len(decoded)
    if char_count > active_limits.max_extracted_chars:
        return _fail(
            filename=clean_name,
            byte_count=byte_count,
            char_count=char_count,
            applied_limit=active_limits.max_extracted_chars,
            error=(
                f"Extracted text length ({char_count:,} characters) exceeds the configured "
                f"limit of {active_limits.max_extracted_chars:,} characters."
            ),
        )

    excerpt = decoded[: active_limits.scan_excerpt_chars]
    return TxtValidationResult(
        ok=True,
        filename=clean_name,
        text=decoded,
        scan_excerpt=excerpt,
        byte_count=byte_count,
        char_count=char_count,
        excerpt_truncated=char_count > active_limits.scan_excerpt_chars,
        error=None,
        applied_limit=None,
    )


def validate_txt_file(
    file_path: str | Path,
    *,
    limits: IntakeLimits | None = None,
) -> TxtValidationResult:
    """Validate a local TXT file on disk without reading oversized payloads into RAM."""
    active_limits = limits if limits is not None else load_intake_limits()
    path = Path(file_path)
    if not path.is_file():
        return _fail(
            filename=path.name,
            byte_count=0,
            error=f"File not found: {path.name or str(path)}.",
        )

    file_size = path.stat().st_size
    if file_size > active_limits.max_upload_bytes:
        return _fail(
            filename=path.name,
            byte_count=file_size,
            applied_limit=active_limits.max_upload_bytes,
            error=(
                f"File size ({file_size:,} bytes) exceeds the configured upload limit "
                f"of {active_limits.max_upload_bytes:,} bytes."
            ),
        )

    return validate_txt_upload(path.read_bytes(), path.name, limits=active_limits)

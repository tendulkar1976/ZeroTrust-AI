"""Read-only adapter for Member 2's shared configuration and contract modules.

Member 1 must not own or duplicate ``settings`` or ``contracts.py``. This
module locates those shared modules at runtime and fails safely with a clear
diagnostic identifying any missing module or setting.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


class MissingConfigurationError(RuntimeError):
    """Raised when required shared configuration or contract data is missing."""


@dataclass(frozen=True)
class IntakeLimits:
    """Validated upload and extraction limits loaded from shared settings."""

    max_upload_bytes: int
    max_extracted_chars: int
    scan_excerpt_chars: int
    allowed_extensions: tuple[str, ...] = (".txt",)


@dataclass(frozen=True)
class BedrockConfig:
    """Validated AWS Bedrock runtime settings loaded from shared settings."""

    aws_region: str
    model_id: str


@dataclass(frozen=True)
class SeedIdentity:
    """One demo principal loaded from Member 2's replaceable seed catalog."""

    principal_id: str
    display_name: str
    record_ids: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class ToolContract:
    """Expected MCP tool schema metadata from Member 2's shared contracts."""

    name: str
    required_args: tuple[str, ...]
    allowed_args: tuple[str, ...]
    description: str = ""


def _import_first(candidates: Sequence[str], label: str) -> Any:
    """Import the first available module from *candidates* or fail safely."""
    for module_name in candidates:
        try:
            return importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            # Only swallow when the target module itself is absent, not a broken
            # transitive import inside the module.
            if exc.name in {module_name, module_name.split(".")[0]}:
                continue
            raise MissingConfigurationError(
                f"Failed to import {label} module '{module_name}': {exc}"
            ) from exc
    joined = ", ".join(candidates)
    raise MissingConfigurationError(
        f"Missing shared {label} module (looked for: {joined}). "
        "Obtain Member 2's shared files before running live checks."
    )


def _load_settings_object() -> Any:
    """Load Member 2's shared settings object or module."""
    module = _import_first(("settings", "zeroai.settings"), "settings")
    for loader_name in ("load_settings", "get_settings"):
        loader = getattr(module, loader_name, None)
        if callable(loader):
            return loader()
    return module


def _extract_value(source: Any, keys: Sequence[str], setting_label: str) -> Any:
    """Read a required setting from an object, dataclass, or mapping."""
    for key in keys:
        if isinstance(source, dict) and key in source and source[key] not in (None, ""):
            return source[key]
        if hasattr(source, key):
            value = getattr(source, key)
            if value not in (None, ""):
                return value
    raise MissingConfigurationError(
        f"Missing required shared setting '{setting_label}' "
        f"(checked keys: {', '.join(keys)})."
    )


def _extract_positive_int(source: Any, keys: Sequence[str], setting_label: str) -> int:
    """Read and validate a strictly positive integer setting."""
    raw = _extract_value(source, keys, setting_label)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise MissingConfigurationError(
            f"Invalid shared setting '{setting_label}': expected positive int, got {raw!r}."
        )
    return raw


def load_intake_limits() -> IntakeLimits:
    """Load TXT upload and extraction limits from shared settings."""
    settings = _load_settings_object()
    max_upload_bytes = _extract_positive_int(
        settings, ("max_upload_bytes", "MAX_UPLOAD_BYTES"), "max_upload_bytes"
    )
    max_extracted_chars = _extract_positive_int(
        settings, ("max_extracted_chars", "MAX_EXTRACTED_CHARS"), "max_extracted_chars"
    )
    scan_excerpt_chars = _extract_positive_int(
        settings, ("scan_excerpt_chars", "SCAN_EXCERPT_CHARS"), "scan_excerpt_chars"
    )
    return IntakeLimits(
        max_upload_bytes=max_upload_bytes,
        max_extracted_chars=max_extracted_chars,
        scan_excerpt_chars=scan_excerpt_chars,
    )


def load_mcp_server_command() -> list[str]:
    """Load the stdio MCP server launch command from shared settings."""
    settings = _load_settings_object()
    raw = _extract_value(
        settings,
        ("mcp_server_command", "MCP_SERVER_COMMAND", "mcp_stdio_command"),
        "mcp_server_command",
    )
    if isinstance(raw, str):
        parts = raw.split()
    elif isinstance(raw, Iterable):
        parts = [str(item) for item in raw]
    else:
        raise MissingConfigurationError(
            f"Invalid 'mcp_server_command': expected command list or string, got {type(raw).__name__}."
        )
    if not parts:
        raise MissingConfigurationError("Shared setting 'mcp_server_command' must not be empty.")
    return parts


def load_bedrock_config() -> BedrockConfig:
    """Load AWS region and Bedrock model ID from shared settings."""
    settings = _load_settings_object()
    aws_region = str(
        _extract_value(settings, ("aws_region", "AWS_REGION", "region"), "aws_region")
    ).strip()
    model_id = str(
        _extract_value(
            settings,
            ("bedrock_model_id", "BEDROCK_MODEL_ID", "model_id"),
            "bedrock_model_id",
        )
    ).strip()
    return BedrockConfig(aws_region=aws_region, model_id=model_id)


def load_contract_tool_names() -> tuple[str, ...]:
    """Load the expected MCP tool names from Member 2's shared contracts.py."""
    contracts = _import_first(("contracts", "zeroai.contracts"), "contract")
    for attr in ("TOOL_NAMES", "MCP_TOOL_NAMES", "EXPECTED_TOOLS", "TOOLS"):
        if hasattr(contracts, attr):
            raw = getattr(contracts, attr)
            if isinstance(raw, dict):
                names = tuple(str(k) for k in raw.keys())
            elif isinstance(raw, Iterable) and not isinstance(raw, (str, bytes)):
                names = tuple(str(item) for item in raw)
            else:
                continue
            if names:
                return names
    raise MissingConfigurationError(
        "Shared contracts module does not expose a non-empty tool list "
        "(expected TOOL_NAMES, MCP_TOOL_NAMES, EXPECTED_TOOLS, or TOOLS)."
    )


def load_turn_limit() -> int:
    """Load the bounded Bedrock agent turn limit from shared settings."""
    settings = _load_settings_object()
    return _extract_positive_int(
        settings,
        ("agent_turn_limit", "AGENT_TURN_LIMIT", "max_agent_turns", "turn_limit"),
        "agent_turn_limit",
    )


def load_contract_allowlist() -> dict[str, ToolContract]:
    """Load allowlisted tool schemas from Member 2's shared contracts.py."""
    contracts = _import_first(("contracts", "zeroai.contracts"), "contract")
    raw_schemas = None
    for attr in ("TOOL_SCHEMAS", "MCP_TOOL_SCHEMAS", "CONTRACT_SCHEMAS"):
        if hasattr(contracts, attr):
            candidate = getattr(contracts, attr)
            if isinstance(candidate, Mapping) and candidate:
                raw_schemas = candidate
                break

    tool_names = load_contract_tool_names()
    allowlist: dict[str, ToolContract] = {}

    if raw_schemas is not None:
        for name in tool_names:
            schema = raw_schemas.get(name)
            if isinstance(schema, Mapping):
                props = schema.get("properties", {})
                allowed = (
                    tuple(str(k) for k in props.keys())
                    if isinstance(props, Mapping)
                    else ()
                )
                req = schema.get("required", ())
                required = (
                    tuple(str(k) for k in req)
                    if isinstance(req, Iterable) and not isinstance(req, (str, bytes))
                    else ()
                )
                allowlist[name] = ToolContract(
                    name=name,
                    required_args=required,
                    allowed_args=allowed,
                    description=str(schema.get("description", "")),
                )
            else:
                allowlist[name] = ToolContract(name=name, required_args=(), allowed_args=())
        return allowlist

    # If contracts.py lists tool names without explicit schema dict, inspect
    # individual TOOL_SPECS / TOOLS dict entries or fall back to empty arg spec
    # only if contracts.py explicitly exported a mapping of tool specs.
    raw_tools = getattr(contracts, "TOOLS", None)
    if isinstance(raw_tools, Mapping):
        for name in tool_names:
            spec = raw_tools.get(name, {})
            if isinstance(spec, Mapping):
                required = tuple(str(x) for x in spec.get("required", ()))
                allowed = tuple(str(x) for x in spec.get("allowed", spec.get("properties", ())))
                allowlist[name] = ToolContract(
                    name=name,
                    required_args=required,
                    allowed_args=allowed,
                    description=str(spec.get("description", "")),
                )
    if len(allowlist) == len(tool_names):
        return allowlist

    raise MissingConfigurationError(
        "Shared contracts module must expose TOOL_SCHEMAS (or TOOLS mapping with "
        "allowed/required parameters) so the agent can enforce schema-valid requests."
    )


def _parse_seed_entries(raw_entries: Any) -> tuple[SeedIdentity, ...]:
    if not isinstance(raw_entries, Iterable) or isinstance(raw_entries, (str, bytes, Mapping)):
        raise MissingConfigurationError("Seed catalog must contain a list of demo identities.")
    identities: list[SeedIdentity] = []
    for entry in raw_entries:
        if not isinstance(entry, Mapping):
            continue
        principal_id = str(
            entry.get("principal_id") or entry.get("user_id") or entry.get("id") or ""
        ).strip()
        if not principal_id:
            continue
        display_name = str(
            entry.get("display_name") or entry.get("name") or principal_id
        ).strip()
        raw_records = entry.get("record_ids") or entry.get("records") or ()
        record_ids = (
            tuple(str(r) for r in raw_records)
            if isinstance(raw_records, Iterable) and not isinstance(raw_records, (str, bytes))
            else ()
        )
        identities.append(
            SeedIdentity(
                principal_id=principal_id,
                display_name=display_name,
                record_ids=record_ids,
                description=str(entry.get("description", "")).strip(),
            )
        )
    if not identities:
        raise MissingConfigurationError("Seed catalog is empty; no valid demo identities found.")
    return tuple(identities)


def load_seed_identities(seed_file: str | Path | None = None) -> tuple[SeedIdentity, ...]:
    """Load demo identities from an explicit seed file or Member 2's seed catalog."""
    if seed_file is not None:
        path = Path(seed_file)
        if not path.is_file():
            raise MissingConfigurationError(f"Seed catalog file not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        entries = payload.get("identities", payload.get("users", payload)) if isinstance(payload, Mapping) else payload
        return _parse_seed_entries(entries)

    # Check shared settings for a configured seed_catalog_path first.
    try:
        settings = _load_settings_object()
        for key in ("seed_catalog_path", "SEED_CATALOG_PATH", "seed_file"):
            val = (
                settings.get(key)
                if isinstance(settings, Mapping)
                else getattr(settings, key, None)
            )
            if val:
                return load_seed_identities(Path(str(val)))
    except MissingConfigurationError:
        pass

    seed_mod = _import_first(("seed", "zeroai.seed", "seed_catalog"), "seed catalog")
    for fn_name in ("load_seed_catalog", "list_identities", "get_identities"):
        fn = getattr(seed_mod, fn_name, None)
        if callable(fn):
            data = fn()
            if isinstance(data, Mapping):
                data = data.get("identities", data.get("users", []))
            return _parse_seed_entries(data)
    for attr in ("IDENTITIES", "SEED_IDENTITIES", "USERS"):
        if hasattr(seed_mod, attr):
            return _parse_seed_entries(getattr(seed_mod, attr))
    raise MissingConfigurationError(
        "Shared seed catalog module does not expose identities "
        "(expected load_seed_catalog(), list_identities(), or IDENTITIES)."
    )


def load_dev_config_file(config_path: str | Path) -> tuple[IntakeLimits, Path, int]:
    """Load explicit Member 1 development config (local intake/session limits only)."""
    path = Path(config_path)
    if not path.is_file():
        raise MissingConfigurationError(f"Member 1 development config file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    limits = IntakeLimits(
        max_upload_bytes=_extract_positive_int(raw, ("max_upload_bytes",), "max_upload_bytes"),
        max_extracted_chars=_extract_positive_int(raw, ("max_extracted_chars",), "max_extracted_chars"),
        scan_excerpt_chars=_extract_positive_int(raw, ("scan_excerpt_chars",), "scan_excerpt_chars"),
    )
    session_root = Path(str(_extract_value(raw, ("session_root",), "session_root")))
    turn_limit = _extract_positive_int(raw, ("agent_turn_limit",), "agent_turn_limit")
    return limits, session_root, turn_limit

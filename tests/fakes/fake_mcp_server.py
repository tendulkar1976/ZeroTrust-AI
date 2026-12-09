"""Test-only stdio MCP server double for Milestone 1 & 2 client/agent tests."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

DEFAULT_TOOLS = (
    "scan_document",
    "read_document",
    "get_protected_record",
    "get_security_report",
)

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "scan_document": {
        "type": "object",
        "properties": {"doc_id": {"type": "string"}},
        "required": ["doc_id"],
    },
    "read_document": {
        "type": "object",
        "properties": {"doc_id": {"type": "string"}},
        "required": ["doc_id"],
    },
    "get_protected_record": {
        "type": "object",
        "properties": {"record_id": {"type": "string"}},
        "required": ["record_id"],
    },
    "get_security_report": {
        "type": "object",
        "properties": {},
        "required": [],
    },
}


def _write_message(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _handle_tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "scan_document":
        return {
            "ok": True,
            "data": {"doc_id": arguments.get("doc_id"), "scan_status": "benign"},
            "error": None,
        }
    if name == "read_document":
        return {
            "ok": True,
            "data": {
                "doc_id": arguments.get("doc_id"),
                "excerpt": "Test-double document excerpt.",
            },
            "error": None,
        }
    if name == "get_protected_record":
        return {
            "ok": True,
            "data": {
                "record_id": arguments.get("record_id"),
                "decision": "ALLOW",
                "reason": "Test-double owned record release",
                "event_id": "evt_test_001",
            },
            "error": None,
        }
    if name == "get_security_report":
        return {
            "ok": True,
            "data": {"events": [{"event_id": "evt_test_001", "decision": "ALLOW"}]},
            "error": None,
        }
    return {"ok": False, "data": None, "error": "Access denied."}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Test-only MCP stdio server double.")
    parser.add_argument(
        "--tools",
        nargs="*",
        default=list(DEFAULT_TOOLS),
        help="Tool names to advertise from tools/list.",
    )
    parser.add_argument(
        "--emit-non-json",
        action="store_true",
        help="Emit a non-JSON line on stdout to test protocol error handling.",
    )
    parser.add_argument(
        "--disconnect-on-call",
        action="store_true",
        help="Exit immediately when tools/call is invoked to simulate transport drop.",
    )
    args = parser.parse_args(argv)

    if args.emit_non_json:
        sys.stdout.write("DEBUG: accidental stdout log\n")
        sys.stdout.flush()
        return 0

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        request = json.loads(line)
        method = request.get("method")
        req_id = request.get("id")

        if method == "initialize":
            _write_message(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "fake-mcp-server", "version": "0.1.0"},
                    },
                }
            )
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            _write_message(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": name,
                                "description": f"Test double for {name}",
                                "inputSchema": TOOL_SCHEMAS.get(
                                    name, {"type": "object", "properties": {}}
                                ),
                            }
                            for name in args.tools
                        ]
                    },
                }
            )
        elif method == "tools/call":
            if args.disconnect_on_call:
                return 1
            params = request.get("params") or {}
            tool_name = str(params.get("name") or "")
            tool_args = dict(params.get("arguments") or {})
            envelope = _handle_tool_call(tool_name, tool_args)
            _write_message(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(envelope)}],
                        "structuredContent": envelope,
                        "isError": not bool(envelope.get("ok")),
                    },
                }
            )
        else:
            if req_id is not None:
                _write_message(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Method not found: {method}"},
                    }
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests for the Milestone 1 & 2 MCP stdio clients (SDK and JSON-RPC)."""

from __future__ import annotations

import io
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from zeroai.mcp_client import (
    McpClientError,
    SdkStdioMcpClient,
    StdioMcpClient,
    main as mcp_main,
    run_smoke_test,
)
from zeroai.settings_adapter import MissingConfigurationError

FAKE_SERVER = Path(__file__).resolve().parent / "fakes" / "fake_mcp_server.py"
EXPECTED_CONTRACT_TOOLS = (
    "scan_document",
    "read_document",
    "get_protected_record",
    "get_security_report",
)


class McpClientSmokeTests(unittest.TestCase):
    def test_smoke_test_matches_four_contract_tools_and_closes_cleanly(self) -> None:
        result = run_smoke_test(
            server_command=[sys.executable, str(FAKE_SERVER)],
            expected_tools=EXPECTED_CONTRACT_TOOLS,
        )
        self.assertTrue(result.matches_contract)
        self.assertTrue(result.closed_cleanly)
        self.assertEqual(result.return_code, 0)
        self.assertEqual(result.returned_tools, EXPECTED_CONTRACT_TOOLS)
        self.assertEqual(result.missing_tools, ())
        self.assertEqual(result.unexpected_tools, ())

    def test_sdk_client_lists_and_calls_tools_and_closes_cleanly(self) -> None:
        with SdkStdioMcpClient([sys.executable, str(FAKE_SERVER)]) as client:
            tools = client.list_tools()
            self.assertEqual(tuple(t["name"] for t in tools), EXPECTED_CONTRACT_TOOLS)
            call_res = client.call_tool("scan_document", {"doc_id": "doc_abc"})
            envelope = call_res.get("structuredContent") or json.loads(
                call_res["content"][0]["text"]
            )
            self.assertTrue(envelope["ok"])
            self.assertEqual(envelope["data"]["doc_id"], "doc_abc")
        self.assertEqual(client.return_code, 0)

    def test_stdlib_client_calls_tools_and_closes_cleanly(self) -> None:
        with StdioMcpClient([sys.executable, str(FAKE_SERVER)]) as client:
            res = client.call_tool("get_protected_record", {"record_id": "rec_1"})
            self.assertTrue(res["structuredContent"]["ok"])
            self.assertEqual(res["structuredContent"]["data"]["record_id"], "rec_1")
        self.assertEqual(client.return_code, 0)

    def test_smoke_test_detects_missing_and_unexpected_tools(self) -> None:
        result = run_smoke_test(
            server_command=[
                sys.executable,
                str(FAKE_SERVER),
                "--tools",
                "scan_document",
                "read_document",
                "unexpected_tool",
            ],
            expected_tools=EXPECTED_CONTRACT_TOOLS,
        )
        self.assertFalse(result.matches_contract)
        self.assertTrue(result.closed_cleanly)
        self.assertEqual(
            result.missing_tools,
            ("get_protected_record", "get_security_report"),
        )
        self.assertEqual(result.unexpected_tools, ("unexpected_tool",))

    def test_smoke_test_rejects_non_json_stdout_noise(self) -> None:
        with self.assertRaises(McpClientError) as ctx:
            run_smoke_test(
                server_command=[sys.executable, str(FAKE_SERVER), "--emit-non-json"],
                expected_tools=EXPECTED_CONTRACT_TOOLS,
                prefer_sdk=False,
            )
        self.assertIn("protocol-only", str(ctx.exception))

    def test_missing_shared_settings_fails_safely(self) -> None:
        with self.assertRaises(MissingConfigurationError) as ctx:
            run_smoke_test()
        self.assertIn("settings", str(ctx.exception))

    def test_cli_reads_shared_settings_and_contracts_when_present(self) -> None:
        fake_settings = types.ModuleType("settings")
        fake_settings.mcp_server_command = [sys.executable, str(FAKE_SERVER)]

        fake_contracts = types.ModuleType("contracts")
        fake_contracts.TOOL_NAMES = EXPECTED_CONTRACT_TOOLS

        stdout_buf = io.StringIO()
        with patch.dict(
            sys.modules, {"settings": fake_settings, "contracts": fake_contracts}
        ):
            with redirect_stdout(stdout_buf):
                exit_code = mcp_main([])

        output = stdout_buf.getvalue()
        self.assertEqual(exit_code, 0)
        for tool_name in EXPECTED_CONTRACT_TOOLS:
            self.assertIn(tool_name, output)
        self.assertIn("Closed cleanly: True", output)
        self.assertIn("Contract match: True", output)


if __name__ == "__main__":
    unittest.main()

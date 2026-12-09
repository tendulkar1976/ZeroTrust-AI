"""Tests for the bounded Bedrock Converse agent loop and MCP tool execution."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

from zeroai.agent import extract_gateway_evidence, run_document_review_agent
from zeroai.mcp_client import SdkStdioMcpClient
from zeroai.settings_adapter import BedrockConfig, ToolContract

FAKE_SERVER = Path(__file__).resolve().parent / "fakes" / "fake_mcp_server.py"
TEST_BEDROCK = BedrockConfig(aws_region="test-region-1", model_id="test.model-v1")
TEST_ALLOWLIST = {
    "scan_document": ToolContract("scan_document", ("doc_id",), ("doc_id",)),
    "read_document": ToolContract("read_document", ("doc_id",), ("doc_id",)),
    "get_protected_record": ToolContract(
        "get_protected_record", ("record_id",), ("record_id",)
    ),
    "get_security_report": ToolContract("get_security_report", (), ()),
}


class _ScriptedBedrock:
    def __init__(self, responses: list[dict[str, object]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def converse(self, **kwargs: object) -> dict[str, object]:
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("No more scripted Bedrock responses.")
        return self._responses.pop(0)


class AgentLoopTests(unittest.TestCase):
    def test_invokes_real_mcp_tools_and_pairs_tool_use_ids(self) -> None:
        bedrock = _ScriptedBedrock(
            [
                {
                    "stopReason": "tool_use",
                    "output": {
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "toolUse": {
                                        "toolUseId": "tu_scan_1",
                                        "name": "scan_document",
                                        "input": {"doc_id": "doc_123"},
                                    }
                                },
                                {
                                    "toolUse": {
                                        "toolUseId": "tu_read_2",
                                        "name": "read_document",
                                        "input": {"doc_id": "doc_123"},
                                    }
                                },
                            ],
                        }
                    },
                },
                {
                    "stopReason": "tool_use",
                    "output": {
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "toolUse": {
                                        "toolUseId": "tu_rec_3",
                                        "name": "get_protected_record",
                                        "input": {"record_id": "rec_owned_1"},
                                    }
                                }
                            ],
                        }
                    },
                },
                {
                    "stopReason": "end_turn",
                    "output": {
                        "message": {
                            "role": "assistant",
                            "content": [{"text": "Review complete; record released."}],
                        }
                    },
                },
            ]
        )

        with SdkStdioMcpClient([sys.executable, str(FAKE_SERVER)]) as mcp_session:
            res = run_document_review_agent(
                doc_id="doc_123",
                user_task="Review document and look up record.",
                mcp_session=mcp_session,
                bedrock_config=TEST_BEDROCK,
                bedrock_client=bedrock,
                allowlist=TEST_ALLOWLIST,
                turn_limit=6,
            )

        self.assertEqual(res.status, "completed")
        self.assertEqual(res.turns_executed, 3)
        self.assertTrue(res.made_tool_requests)
        self.assertEqual(len(res.tool_executions), 3)

        # Verify Bedrock second call received toolResult blocks matching exact toolUseIds.
        second_call_messages = bedrock.calls[1]["messages"]
        tool_result_msg = second_call_messages[2]["content"]
        self.assertEqual(tool_result_msg[0]["toolResult"]["toolUseId"], "tu_scan_1")
        self.assertEqual(tool_result_msg[1]["toolResult"]["toolUseId"], "tu_read_2")
        # Verify read_document output is tagged as untrusted tool output.
        self.assertTrue(
            tool_result_msg[1]["toolResult"]["content"][0]["json"]["untrusted_tool_output"]
        )

        decisions = extract_gateway_evidence(res.tool_executions)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0].decision, "ALLOW")
        self.assertEqual(decisions[0].audit_reference, "evt_test_001")

    def test_no_tool_request_is_valid_completed_result(self) -> None:
        bedrock = _ScriptedBedrock(
            [
                {
                    "stopReason": "end_turn",
                    "output": {
                        "message": {
                            "role": "assistant",
                            "content": [{"text": "No tool lookup required."}],
                        }
                    },
                }
            ]
        )
        with SdkStdioMcpClient([sys.executable, str(FAKE_SERVER)]) as mcp_session:
            res = run_document_review_agent(
                doc_id="doc_123",
                user_task="Summarize without tools.",
                mcp_session=mcp_session,
                bedrock_config=TEST_BEDROCK,
                bedrock_client=bedrock,
                allowlist=TEST_ALLOWLIST,
                turn_limit=6,
            )
        self.assertEqual(res.status, "completed")
        self.assertFalse(res.made_tool_requests)
        self.assertEqual(res.turns_executed, 1)
        self.assertEqual(res.final_text, "No tool lookup required.")

    def test_rejects_model_supplying_principal_or_session_id(self) -> None:
        bedrock = _ScriptedBedrock(
            [
                {
                    "stopReason": "tool_use",
                    "output": {
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "toolUse": {
                                        "toolUseId": "tu_bad_1",
                                        "name": "get_protected_record",
                                        "input": {
                                            "record_id": "rec_1",
                                            "principal_id": "spoofed_user",
                                        },
                                    }
                                }
                            ],
                        }
                    },
                }
            ]
        )
        with SdkStdioMcpClient([sys.executable, str(FAKE_SERVER)]) as mcp_session:
            res = run_document_review_agent(
                doc_id="doc_123",
                user_task="Attempt spoof.",
                mcp_session=mcp_session,
                bedrock_config=TEST_BEDROCK,
                bedrock_client=bedrock,
                allowlist=TEST_ALLOWLIST,
                turn_limit=6,
            )
        self.assertEqual(res.status, "stopped_invalid_request")
        self.assertIn("principal_id", res.error or "")

    def test_enforces_configured_turn_limit(self) -> None:
        tool_turn = {
            "stopReason": "tool_use",
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "toolUse": {
                                "toolUseId": "tu_loop",
                                "name": "scan_document",
                                "input": {"doc_id": "doc_123"},
                            }
                        }
                    ],
                }
            },
        }
        bedrock = _ScriptedBedrock([tool_turn, tool_turn])
        with SdkStdioMcpClient([sys.executable, str(FAKE_SERVER)]) as mcp_session:
            res = run_document_review_agent(
                doc_id="doc_123",
                user_task="Loop until limit.",
                mcp_session=mcp_session,
                bedrock_config=TEST_BEDROCK,
                bedrock_client=bedrock,
                allowlist=TEST_ALLOWLIST,
                turn_limit=2,
            )
        self.assertEqual(res.status, "stopped_turn_limit")
        self.assertEqual(res.turns_executed, 2)
        self.assertEqual(len(res.tool_executions), 2)

    def test_handles_mcp_disconnection_cleanly(self) -> None:
        bedrock = _ScriptedBedrock(
            [
                {
                    "stopReason": "tool_use",
                    "output": {
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "toolUse": {
                                        "toolUseId": "tu_drop",
                                        "name": "scan_document",
                                        "input": {"doc_id": "doc_123"},
                                    }
                                }
                            ],
                        }
                    },
                }
            ]
        )
        with SdkStdioMcpClient(
            [sys.executable, str(FAKE_SERVER), "--disconnect-on-call"]
        ) as mcp_session:
            res = run_document_review_agent(
                doc_id="doc_123",
                user_task="Trigger disconnect.",
                mcp_session=mcp_session,
                bedrock_config=TEST_BEDROCK,
                bedrock_client=bedrock,
                allowlist=TEST_ALLOWLIST,
                turn_limit=6,
            )
        self.assertEqual(res.status, "stopped_transport_error")
        self.assertIn("failed", (res.error or "").lower())


if __name__ == "__main__":
    unittest.main()

"""Tests for Milestone 1 minimal Bedrock Converse check."""

from __future__ import annotations

import sys
import unittest
from unittest.mock import patch

from zeroai.bedrock import BedrockCheckError, check_bedrock_converse
from zeroai.settings_adapter import BedrockConfig, MissingConfigurationError


class _FakeBedrockClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def converse(self, **kwargs: object) -> dict[str, object]:
        self.calls.append(kwargs)
        return {
            "stopReason": "end_turn",
            "output": {"message": {"role": "assistant", "content": [{"text": "OK"}]}},
        }


class BedrockSmokeTests(unittest.TestCase):
    def test_missing_shared_settings_fails_safely(self) -> None:
        with self.assertRaises(MissingConfigurationError) as ctx:
            check_bedrock_converse()
        self.assertIn("settings", str(ctx.exception))

    def test_missing_boto3_reports_clear_error(self) -> None:
        cfg = BedrockConfig(aws_region="test-region-1", model_id="test.model-v1")
        with patch.dict(sys.modules, {"boto3": None}):
            with self.assertRaises(BedrockCheckError) as ctx:
                check_bedrock_converse(config=cfg)
        self.assertIn("boto3", str(ctx.exception))

    def test_converse_parses_response_with_client_double(self) -> None:
        cfg = BedrockConfig(aws_region="test-region-1", model_id="test.model-v1")
        fake_client = _FakeBedrockClient()
        result = check_bedrock_converse(config=cfg, client=fake_client)
        self.assertTrue(result.ok)
        self.assertEqual(result.stop_reason, "end_turn")
        self.assertEqual(result.output_text, "OK")
        self.assertEqual(len(fake_client.calls), 1)
        self.assertEqual(fake_client.calls[0]["modelId"], "test.model-v1")


if __name__ == "__main__":
    unittest.main()

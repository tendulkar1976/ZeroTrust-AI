"""Minimal Bedrock Converse connectivity check for Milestone 1.

Loads AWS region and model ID strictly from Member 2's shared configuration
and relies on the standard AWS SDK credential chain (never hardcoded keys).
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import sys
from typing import Any, Sequence

from zeroai.settings_adapter import (
    BedrockConfig,
    MissingConfigurationError,
    load_bedrock_config,
)


class BedrockCheckError(RuntimeError):
    """Raised when boto3 is unavailable or the Bedrock Converse call fails."""


@dataclass(frozen=True)
class BedrockSmokeResult:
    """Result of a single minimal Bedrock Converse invocation."""

    ok: bool
    aws_region: str
    model_id: str
    stop_reason: str | None
    output_text: str


def _create_bedrock_runtime_client(aws_region: str) -> Any:
    try:
        boto3 = importlib.import_module("boto3")
    except ModuleNotFoundError as exc:
        raise BedrockCheckError(
            "Python package 'boto3' is not installed in the active environment. "
            "Install dependencies from Member 2's lockfile first."
        ) from exc
    return boto3.client("bedrock-runtime", region_name=aws_region)


def check_bedrock_converse(
    *,
    config: BedrockConfig | None = None,
    client: Any | None = None,
) -> BedrockSmokeResult:
    """Run one minimal Bedrock Converse check using configured region and model ID."""
    active_config = config if config is not None else load_bedrock_config()
    runtime_client = (
        client
        if client is not None
        else _create_bedrock_runtime_client(active_config.aws_region)
    )

    try:
        response = runtime_client.converse(
            modelId=active_config.model_id,
            messages=[
                {
                    "role": "user",
                    "content": [{"text": "Reply with OK."}],
                }
            ],
            inferenceConfig={"maxTokens": 16, "temperature": 0.0},
        )
    except Exception as exc:
        raise BedrockCheckError(
            f"Bedrock Converse check failed for model '{active_config.model_id}' "
            f"in region '{active_config.aws_region}': {exc}"
        ) from exc

    stop_reason = response.get("stopReason")
    content_blocks = (
        response.get("output", {}).get("message", {}).get("content", [])
    )
    texts = [
        str(block["text"])
        for block in content_blocks
        if isinstance(block, dict) and "text" in block
    ]
    return BedrockSmokeResult(
        ok=True,
        aws_region=active_config.aws_region,
        model_id=active_config.model_id,
        stop_reason=str(stop_reason) if stop_reason is not None else None,
        output_text="".join(texts).strip(),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the minimal Bedrock Converse check."""
    _ = argv
    try:
        result = check_bedrock_converse()
    except MissingConfigurationError as exc:
        print(f"CONFIGURATION MISSING: {exc}", file=sys.stderr)
        return 2
    except BedrockCheckError as exc:
        print(f"BEDROCK CHECK FAILED: {exc}", file=sys.stderr)
        return 1

    print(
        f"Bedrock Converse OK | region={result.aws_region} "
        f"| model={result.model_id} | stopReason={result.stop_reason} "
        f"| text={result.output_text!r}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

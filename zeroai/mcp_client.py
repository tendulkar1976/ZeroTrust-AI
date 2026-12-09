"""MCP stdio client and Milestone 1 smoke test for Member 2's MCP server.

Uses the official MCP Python SDK (``mcp.ClientSession`` + ``stdio_client``) when
installed, with a clean stdlib JSON-RPC 2.0 stdio transport also supported.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass
import importlib
import json
import subprocess
import sys
import threading
from typing import Any, Mapping, Sequence

from zeroai.settings_adapter import (
    MissingConfigurationError,
    load_contract_tool_names,
    load_mcp_server_command,
)

MCP_PROTOCOL_VERSION = "2024-11-05"


class McpClientError(RuntimeError):
    """Raised when the stdio MCP client fails to communicate or close cleanly."""


@dataclass(frozen=True)
class SmokeTestResult:
    """Outcome of connecting to the MCP server and comparing listed tools."""

    server_command: tuple[str, ...]
    returned_tools: tuple[str, ...]
    expected_tools: tuple[str, ...]
    missing_tools: tuple[str, ...]
    unexpected_tools: tuple[str, ...]
    matches_contract: bool
    closed_cleanly: bool
    return_code: int | None


def _normalize_sdk_tool(tool: Any) -> dict[str, Any]:
    if hasattr(tool, "model_dump"):
        dumped = tool.model_dump(by_alias=True, exclude_none=True)
        return dict(dumped)
    return {
        "name": getattr(tool, "name", ""),
        "description": getattr(tool, "description", "") or "",
        "inputSchema": getattr(tool, "input_schema", None)
        or getattr(tool, "inputSchema", None)
        or {"type": "object", "properties": {}},
    }


def _normalize_sdk_call_result(result: Any) -> dict[str, Any]:
    if hasattr(result, "model_dump"):
        dumped = result.model_dump(by_alias=True, exclude_none=True)
        if "is_error" in dumped and "isError" not in dumped:
            dumped["isError"] = dumped.pop("is_error")
        if "structured_content" in dumped and "structuredContent" not in dumped:
            dumped["structuredContent"] = dumped.pop("structured_content")
        return dict(dumped)
    return {
        "isError": bool(
            getattr(result, "is_error", getattr(result, "isError", False))
        ),
        "structuredContent": getattr(
            result, "structured_content", getattr(result, "structuredContent", None)
        ),
        "content": list(getattr(result, "content", []) or []),
    }


class SdkStdioMcpClient:
    """Synchronous wrapper around the official ``mcp`` Python SDK stdio client."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        close_timeout_s: float = 5.0,
    ) -> None:
        if not command:
            raise ValueError("MCP server command must not be empty.")
        self._command = [str(part) for part in command]
        self._env = env
        self._close_timeout_s = close_timeout_s
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: Any = None
        self._stop_event: asyncio.Event | None = None
        self._ready_event = threading.Event()
        self._startup_error: BaseException | None = None
        self._closed = False
        self.return_code: int | None = None

    def __enter__(self) -> "SdkStdioMcpClient":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def connect(self) -> dict[str, Any]:
        """Start the background event loop, launch stdio server, and initialize session."""
        if self._thread is not None:
            raise McpClientError("MCP SDK client is already connected.")

        mcp_mod = importlib.import_module("mcp")
        stdio_mod = importlib.import_module("mcp.client.stdio")
        client_session_cls = mcp_mod.ClientSession
        stdio_client = stdio_mod.stdio_client
        server_params_cls = stdio_mod.StdioServerParameters

        params = server_params_cls(
            command=self._command[0],
            args=self._command[1:],
            env=self._env,
        )
        init_holder: dict[str, Any] = {}

        async def _runner() -> None:
            self._stop_event = asyncio.Event()
            try:
                async with AsyncExitStack() as stack:
                    read_stream, write_stream = await stack.enter_async_context(
                        stdio_client(params)
                    )
                    session = await stack.enter_async_context(
                        client_session_cls(read_stream, write_stream)
                    )
                    init_res = await session.initialize()
                    if hasattr(init_res, "model_dump"):
                        init_holder["init"] = init_res.model_dump(
                            by_alias=True, exclude_none=True
                        )
                    else:
                        init_holder["init"] = {}
                    self._session = session
                    self._ready_event.set()
                    await self._stop_event.wait()
                self.return_code = 0
            except BaseException as exc:
                self._startup_error = exc
                self._ready_event.set()
                if self.return_code is None:
                    self.return_code = 1

        def _thread_main() -> None:
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(_runner())
            finally:
                loop.close()

        self._thread = threading.Thread(
            target=_thread_main, name="zeroai-mcp-sdk", daemon=True
        )
        self._thread.start()
        self._ready_event.wait(timeout=10.0)

        if self._startup_error is not None:
            err = self._startup_error
            self.close()
            raise McpClientError(
                f"Failed to connect via official MCP SDK to {self._command!r}: {err}"
            ) from err
        if self._session is None:
            self.close()
            raise McpClientError("Timed out initializing official MCP SDK stdio client.")
        return init_holder.get("init", {})

    def _run_coro(self, coro: Any) -> Any:
        if self._loop is None or self._session is None or self._closed:
            raise McpClientError("MCP SDK client is not connected.")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=15.0)
        except Exception as exc:
            raise McpClientError(f"MCP SDK call failed: {exc}") from exc

    def list_tools(self) -> list[dict[str, Any]]:
        """List all tools advertised by the connected MCP server."""

        async def _list() -> list[dict[str, Any]]:
            tools: list[dict[str, Any]] = []
            cursor: str | None = None
            while True:
                res = (
                    await self._session.list_tools(cursor=cursor)
                    if cursor
                    else await self._session.list_tools()
                )
                for item in getattr(res, "tools", []) or []:
                    tools.append(_normalize_sdk_tool(item))
                next_cursor = getattr(res, "next_cursor", None) or getattr(
                    res, "nextCursor", None
                )
                if not next_cursor:
                    break
                cursor = str(next_cursor)
            return tools

        return self._run_coro(_list())

    def call_tool(
        self, name: str, arguments: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Invoke an MCP tool over the active SDK ClientSession."""

        async def _call() -> dict[str, Any]:
            res = await self._session.call_tool(
                name, dict(arguments) if arguments is not None else {}
            )
            return _normalize_sdk_call_result(res)

        return self._run_coro(_call())

    def close(self) -> bool:
        """Signal the SDK context manager to exit and wait for clean thread/process stop."""
        if self._closed:
            return True
        self._closed = True
        if self._loop is not None and self._stop_event is not None:
            try:
                self._loop.call_soon_threadsafe(self._stop_event.set)
            except RuntimeError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=self._close_timeout_s)
        clean = self._thread is None or not self._thread.is_alive()
        self._session = None
        return clean and (self.return_code in (0, None))


class StdioMcpClient:
    """Minimal newline-delimited JSON-RPC 2.0 MCP client over stdio."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        close_timeout_s: float = 3.0,
    ) -> None:
        if not command:
            raise ValueError("MCP server command must not be empty.")
        self._command = [str(part) for part in command]
        self._env = env
        self._close_timeout_s = close_timeout_s
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1
        self._closed = False
        self.return_code: int | None = None

    def __enter__(self) -> "StdioMcpClient":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def connect(self) -> dict[str, Any]:
        """Launch the child MCP server and complete the MCP initialize handshake."""
        if self._proc is not None:
            raise McpClientError("MCP client is already connected.")
        try:
            self._proc = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=self._env,
            )
        except OSError as exc:
            raise McpClientError(
                f"Failed to launch MCP server command {self._command!r}: {exc}"
            ) from exc

        try:
            init_result = self._request(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "zeroai-mcp-client", "version": "0.1.0"},
                },
            )
            self._notify("notifications/initialized")
            return init_result
        except Exception:
            self.close()
            raise

    def list_tools(self) -> list[dict[str, Any]]:
        """Call ``tools/list`` (following pagination cursors if present)."""
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            params: dict[str, Any] = {}
            if cursor is not None:
                params["cursor"] = cursor
            result = self._request("tools/list", params)
            page = result.get("tools")
            if not isinstance(page, list):
                raise McpClientError(
                    f"Malformed tools/list response: expected list under 'tools', got {page!r}."
                )
            for item in page:
                if not isinstance(item, dict) or "name" not in item:
                    raise McpClientError(f"Malformed tool entry in tools/list: {item!r}.")
                tools.append(item)
            next_cursor = result.get("nextCursor")
            if not next_cursor:
                break
            cursor = str(next_cursor)
        return tools

    def call_tool(
        self, name: str, arguments: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Call ``tools/call`` for a specific tool name and JSON arguments."""
        params: dict[str, Any] = {
            "name": name,
            "arguments": dict(arguments) if arguments is not None else {},
        }
        return self._request("tools/call", params)

    def close(self) -> bool:
        """Close stdin, wait for clean exit, terminate if needed, and release pipes."""
        if self._closed or self._proc is None:
            return True
        proc = self._proc
        closed_cleanly = True
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except OSError:
                    closed_cleanly = False

            try:
                self.return_code = proc.wait(timeout=self._close_timeout_s)
            except subprocess.TimeoutExpired:
                closed_cleanly = False
                proc.terminate()
                try:
                    self.return_code = proc.wait(timeout=self._close_timeout_s)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    self.return_code = proc.wait()
        finally:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except OSError:
                        pass
            self._closed = True
        return closed_cleanly and self.return_code == 0

    def _send_json(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise McpClientError("MCP client is not connected.")
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        try:
            self._proc.stdin.write(line)
            self._proc.stdin.flush()
        except OSError as exc:
            raise McpClientError(f"Failed writing to MCP server stdin: {exc}") from exc

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._send_json(payload)

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        request_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params
        self._send_json(payload)

        if self._proc is None or self._proc.stdout is None:
            raise McpClientError("MCP client stdout pipe is unavailable.")

        while True:
            raw_line = self._proc.stdout.readline()
            if raw_line == "":
                stderr_text = ""
                if self._proc.stderr is not None and not self._proc.stderr.closed:
                    try:
                        stderr_text = self._proc.stderr.read().strip()
                    except OSError:
                        stderr_text = ""
                detail = f" Stderr: {stderr_text}" if stderr_text else ""
                raise McpClientError(
                    f"MCP server closed stdout before answering '{method}'.{detail}"
                )
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                message = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise McpClientError(
                    f"Non-JSON line received on MCP stdout (stdout must remain protocol-only): {stripped!r}"
                ) from exc

            if message.get("id") != request_id:
                continue
            if "error" in message and message["error"] is not None:
                raise McpClientError(
                    f"MCP server returned JSON-RPC error for '{method}': {message['error']}"
                )
            result = message.get("result")
            if not isinstance(result, dict):
                raise McpClientError(
                    f"Malformed JSON-RPC result for '{method}': {message!r}"
                )
            return result


def create_mcp_client(
    command: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    prefer_sdk: bool = True,
    close_timeout_s: float = 3.0,
) -> SdkStdioMcpClient | StdioMcpClient:
    """Create the official MCP SDK stdio client when installed, else stdlib JSON-RPC."""
    if prefer_sdk:
        try:
            importlib.import_module("mcp.client.stdio")
            return SdkStdioMcpClient(
                command, env=env, close_timeout_s=max(close_timeout_s, 5.0)
            )
        except ModuleNotFoundError:
            pass
    return StdioMcpClient(command, env=env, close_timeout_s=close_timeout_s)


def compare_tools(
    returned_tools: Sequence[str], expected_tools: Sequence[str]
) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    """Compare listed tool names against expected contract tool names."""
    returned_set = set(returned_tools)
    expected_set = set(expected_tools)
    missing = tuple(name for name in expected_tools if name not in returned_set)
    unexpected = tuple(name for name in returned_tools if name not in expected_set)
    matches = not missing and not unexpected and len(returned_tools) == len(expected_tools)
    return missing, unexpected, matches


def run_smoke_test(
    server_command: Sequence[str] | None = None,
    expected_tools: Sequence[str] | None = None,
    *,
    close_timeout_s: float = 3.0,
    prefer_sdk: bool = True,
) -> SmokeTestResult:
    """Launch the stdio MCP server, list tools, compare with contract, and close cleanly."""
    resolved_cmd = tuple(
        server_command if server_command is not None else load_mcp_server_command()
    )
    resolved_expected = tuple(
        expected_tools if expected_tools is not None else load_contract_tool_names()
    )

    client = create_mcp_client(
        resolved_cmd, prefer_sdk=prefer_sdk, close_timeout_s=close_timeout_s
    )
    client.connect()
    try:
        tools = client.list_tools()
    finally:
        closed_cleanly = client.close()

    returned_names = tuple(str(tool["name"]) for tool in tools)
    missing, unexpected, matches = compare_tools(returned_names, resolved_expected)
    return SmokeTestResult(
        server_command=resolved_cmd,
        returned_tools=returned_names,
        expected_tools=resolved_expected,
        missing_tools=missing,
        unexpected_tools=unexpected,
        matches_contract=matches,
        closed_cleanly=closed_cleanly,
        return_code=client.return_code,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the Milestone 1 MCP stdio smoke test."""
    parser = argparse.ArgumentParser(
        description="Run the Milestone 1 MCP stdio client smoke test."
    )
    parser.add_argument(
        "--server-cmd",
        nargs="+",
        default=None,
        help="Optional override for the stdio MCP server command (defaults to shared settings).",
    )
    args = parser.parse_args(argv)

    try:
        result = run_smoke_test(server_command=args.server_cmd)
    except MissingConfigurationError as exc:
        print(f"CONFIGURATION MISSING: {exc}", file=sys.stderr)
        return 2
    except McpClientError as exc:
        print(f"MCP SMOKE TEST ERROR: {exc}", file=sys.stderr)
        return 1

    print("Listed MCP tools:")
    for name in result.returned_tools:
        print(f"  - {name}")
    print(f"Expected contract tools: {', '.join(result.expected_tools)}")
    print(f"Closed cleanly: {result.closed_cleanly} (exit code: {result.return_code})")
    if result.missing_tools:
        print(f"Missing contract tools: {', '.join(result.missing_tools)}")
    if result.unexpected_tools:
        print(f"Unexpected tools: {', '.join(result.unexpected_tools)}")
    print(f"Contract match: {result.matches_contract}")
    return 0 if (result.matches_contract and result.closed_cleanly) else 1


if __name__ == "__main__":
    raise SystemExit(main())

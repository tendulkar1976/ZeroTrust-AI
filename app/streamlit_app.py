"""ZeroTrust AI — Member 1 Streamlit Application (One-Screen Flow).

Starts cleanly even when Member 2's shared settings, seed catalog, AWS
credentials, or MCP server are not yet configured. Disables only affected
actions, explains what is missing, and never fabricates Bedrock scans,
gateway decisions, or audit receipts.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

# Ensure repo root is importable regardless of launch working directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st

from zeroai.agent import (
    AgentRunResult,
    GatewayDecisionView,
    extract_gateway_evidence,
    run_document_review_agent,
)
from zeroai.intake import TxtValidationResult, validate_txt_upload
from zeroai.mcp_client import McpClientError, create_mcp_client
from zeroai.scan import (
    EffectiveScanView,
    ScanReport,
    apply_scan_simulation,
    scan_document_content,
)
from zeroai.session_store import SessionLifecycleManager, StoredDocument, load_session_root
from zeroai.settings_adapter import (
    BedrockConfig,
    IntakeLimits,
    MissingConfigurationError,
    SeedIdentity,
    ToolContract,
    load_bedrock_config,
    load_contract_allowlist,
    load_dev_config_file,
    load_intake_limits,
    load_mcp_server_command,
    load_seed_identities,
    load_turn_limit,
)

DEV_CONFIG_PATH = REPO_ROOT / "app" / "dev_config.json"


def _clear_run_results() -> None:
    """Clear all upload, scan, agent, and gateway results so stale data never persists."""
    for key in (
        "validation_result",
        "scan_report",
        "effective_scan",
        "stored_doc",
        "agent_result",
        "gateway_decisions",
        "agent_error",
    ):
        st.session_state[key] = None


def _clear_agent_results() -> None:
    """Clear previous agent and gateway decision views before a new run or on failure."""
    for key in ("agent_result", "gateway_decisions", "agent_error"):
        st.session_state[key] = None


def _probe_optional(loader: Any) -> tuple[Any | None, str | None]:
    try:
        return loader(), None
    except MissingConfigurationError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, str(exc)


def _check_boto3_installed() -> tuple[bool, str | None]:
    try:
        import boto3  # noqa: F401

        return True, None
    except ModuleNotFoundError:
        return False, "Python package 'boto3' is not installed."


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "session_manager": None,
        "active_principal_id": "",
        "last_upload_token": None,
        "validation_result": None,
        "scan_report": None,
        "effective_scan": None,
        "stored_doc": None,
        "agent_result": None,
        "gateway_decisions": None,
        "agent_error": None,
        "use_dev_config": False,
        "dev_seed_path": "",
        "dev_principal_input": "",
        "uploader_nonce": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main() -> None:
    st.set_page_config(page_title="ZeroTrust AI — Case Note Review", layout="wide")
    _init_session_state()

    st.title("ZeroTrust AI — Case Note Intake & Review")
    st.caption(
        "Member 1 AI application: UTF-8 TXT intake validation, local rules + Bedrock scan, "
        "and bounded MCP document review."
    )

    # Probe Member 2 shared configuration & runtime dependencies without fabricating values.
    shared_limits, limits_err = _probe_optional(load_intake_limits)
    shared_session_root, root_err = _probe_optional(load_session_root)
    shared_turn_limit, turn_err = _probe_optional(load_turn_limit)
    bedrock_cfg, bedrock_err = _probe_optional(load_bedrock_config)
    mcp_cmd, mcp_err = _probe_optional(load_mcp_server_command)
    contract_allowlist, contract_err = _probe_optional(load_contract_allowlist)
    boto3_ok, boto3_err = _check_boto3_installed()

    # Optional explicit Member 1 development config for local upload/rule testing.
    dev_enabled = False
    active_limits: IntakeLimits | None = shared_limits
    active_session_root: Path | None = shared_session_root
    active_turn_limit: int | None = shared_turn_limit
    dev_config_err: str | None = None

    with st.expander("Configuration & Service Readiness", expanded=(shared_limits is None)):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Shared Backend Components (Member 2)**")
            st.write(f"- Shared `settings` (intake/session): {'Ready' if shared_limits and shared_session_root else f'Missing ({limits_err or root_err})'}")
            st.write(f"- Shared `contracts.py` allowlist: {'Ready' if contract_allowlist else f'Missing ({contract_err})'}")
            st.write(f"- MCP stdio server command: {'Ready' if mcp_cmd else f'Missing ({mcp_err})'}")
        with col2:
            st.markdown("**Cloud & Model Components**")
            st.write(f"- `boto3` package: {'Installed' if boto3_ok else f'Missing ({boto3_err})'}")
            st.write(
                f"- Bedrock config (region/model): "
                f"{f'Ready ({bedrock_cfg.aws_region} / {bedrock_cfg.model_id})' if bedrock_cfg else f'Missing ({bedrock_err})'}"
            )

        if shared_limits is None or shared_session_root is None:
            st.info(
                "Member 2's shared `settings` module is not available yet. "
                "You can enable the explicit Member 1 local development config (`app/dev_config.json`) "
                "below to test TXT validation, local rule scanning, and session file creation offline. "
                "Bedrock and MCP actions remain disabled until real configuration is present."
            )
            dev_enabled = st.checkbox(
                "Use explicit Member 1 local development config (app/dev_config.json)",
                key="use_dev_config",
            )
            if dev_enabled:
                try:
                    dev_limits, dev_root, dev_turns = load_dev_config_file(DEV_CONFIG_PATH)
                    active_limits = active_limits or dev_limits
                    active_session_root = active_session_root or (REPO_ROOT / dev_root)
                    active_turn_limit = active_turn_limit or dev_turns
                    st.success(
                        f"Loaded Member 1 local dev config: max_upload_bytes={dev_limits.max_upload_bytes:,}, "
                        f"max_extracted_chars={dev_limits.max_extracted_chars:,}, "
                        f"scan_excerpt_chars={dev_limits.scan_excerpt_chars:,}, "
                        f"session_root={dev_root}"
                    )
                except Exception as exc:
                    dev_config_err = str(exc)
                    st.error(f"Failed loading Member 1 development config: {dev_config_err}")

    # ------------------------------------------------------------------
    # 1. Demo Identity & Session Selection
    # ------------------------------------------------------------------
    st.subheader("1. Demo Identity & Session")

    seed_file_override: str | None = None
    if st.session_state.get("use_dev_config"):
        seed_input = st.text_input(
            "Optional replaceable seed catalog JSON path (for local testing)",
            key="dev_seed_path",
            placeholder="Path to a replaceable seed JSON file (leave blank if none)",
        ).strip()
        if seed_input:
            seed_file_override = seed_input

    seed_identities, seed_err = _probe_optional(
        lambda: load_seed_identities(seed_file_override)
    )

    selected_principal_id = ""
    selected_identity_obj: SeedIdentity | None = None

    if seed_identities:
        options = {f"{item.display_name} ({item.principal_id})": item for item in seed_identities}
        chosen_label = st.selectbox(
            "Select demo identity (from configured seed catalog)",
            options=list(options.keys()),
            key="identity_selector",
        )
        selected_identity_obj = options[chosen_label]
        selected_principal_id = selected_identity_obj.principal_id
        if selected_identity_obj.record_ids:
            st.caption(f"Seed record IDs for this catalog entry: {', '.join(selected_identity_obj.record_ids)}")
    else:
        st.warning(f"Seed catalog unavailable: {seed_err}")
        if st.session_state.get("use_dev_config"):
            selected_principal_id = st.text_input(
                "Local test session label (no default hardcoded user)",
                key="dev_principal_input",
                placeholder="Enter a temporary session label to test local TXT upload",
            ).strip()

    # Manage session lifecycle cleanly across identity changes.
    manager: SessionLifecycleManager | None = st.session_state["session_manager"]
    if active_session_root is not None:
        if manager is None or manager._override_root != active_session_root:
            if manager is not None:
                manager.close()
            manager = SessionLifecycleManager(session_root=active_session_root)
            st.session_state["session_manager"] = manager

    previous_principal = st.session_state["active_principal_id"]
    if selected_principal_id != previous_principal:
        # Changing identity closes prior MCP subprocess, removes prior session files, and clears UI results.
        if manager is not None:
            manager.close()
        _clear_run_results()
        st.session_state["active_principal_id"] = selected_principal_id
        if manager is not None and selected_principal_id and active_session_root is not None:
            manager.start_or_switch_identity(selected_principal_id)
    elif (
        manager is not None
        and selected_principal_id
        and manager.workspace is None
        and active_session_root is not None
    ):
        manager.start_or_switch_identity(selected_principal_id)

    sess_col1, sess_col2 = st.columns([3, 1])
    with sess_col1:
        if manager is not None and manager.workspace is not None:
            st.caption(
                f"Active session: `{manager.workspace.session_id}` | "
                f"Principal: `{manager.workspace.principal_id}`"
            )
        else:
            st.caption("No active session yet. Select an identity or enable local dev config + session label.")
    with sess_col2:
        if st.button("Reset Session & Clean Files", key="reset_session_btn"):
            if manager is not None:
                manager.close()
            _clear_run_results()
            st.session_state["uploader_nonce"] += 1
            if manager is not None and selected_principal_id and active_session_root is not None:
                manager.start_or_switch_identity(selected_principal_id)
            st.rerun()

    # ------------------------------------------------------------------
    # 2. TXT Upload, Validation & Scan
    # ------------------------------------------------------------------
    st.subheader("2. Upload Case Note (.txt) & Scan")

    uploader_key = f"txt_uploader_{st.session_state['uploader_nonce']}"
    uploaded_file = st.file_uploader(
        "Upload a UTF-8 .txt case note",
        type=["txt"],
        key=uploader_key,
    )

    if uploaded_file is not None:
        upload_bytes = uploaded_file.getvalue()
        upload_token = (uploaded_file.name, len(upload_bytes), hash(upload_bytes))
    else:
        upload_bytes = None
        upload_token = None

    if upload_token != st.session_state["last_upload_token"]:
        # A newly selected or cleared file invalidates prior scan/agent/gateway results immediately.
        st.session_state["last_upload_token"] = upload_token
        _clear_run_results()

    ctl_col1, ctl_col2, ctl_col3 = st.columns([2, 2, 1])
    with ctl_col1:
        force_benign = st.checkbox(
            "Forced-benign evaluation (overrides scanner verdict only; never manufactures gateway decisions)",
            key="force_benign_chk",
        )
    with ctl_col2:
        can_validate = (
            uploaded_file is not None
            and active_limits is not None
            and active_session_root is not None
            and bool(selected_principal_id)
        )
        validate_clicked = st.button(
            "Validate & Scan Document",
            type="primary",
            disabled=not can_validate,
            key="validate_scan_btn",
        )
    with ctl_col3:
        if st.button("Start Fresh Document", key="fresh_doc_btn"):
            _clear_run_results()
            st.session_state["last_upload_token"] = None
            st.session_state["uploader_nonce"] += 1
            st.rerun()

    if uploaded_file is not None and not can_validate:
        missing_reasons = []
        if active_limits is None or active_session_root is None:
            missing_reasons.append("shared settings (or explicit Member 1 dev config)")
        if not selected_principal_id:
            missing_reasons.append("a selected identity / local session label")
        st.warning(f"Upload action disabled until configured: {', '.join(missing_reasons)}.")

    if validate_clicked and uploaded_file is not None and active_limits is not None and manager is not None:
        _clear_run_results()
        assert upload_bytes is not None
        val_res = validate_txt_upload(
            upload_bytes, uploaded_file.name, limits=active_limits
        )
        st.session_state["validation_result"] = val_res

        if val_res.ok:
            scan_report = scan_document_content(
                val_res,
                bedrock_config=bedrock_cfg,
            )
            effective_view = apply_scan_simulation(scan_report, force_benign=force_benign)
            workspace = manager.start_or_switch_identity(selected_principal_id)
            stored_doc = workspace.save_document_and_scan(
                val_res,
                scan_report,
                effective_view=effective_view,
            )
            st.session_state["scan_report"] = scan_report
            st.session_state["effective_scan"] = effective_view
            st.session_state["stored_doc"] = stored_doc

    val_res: TxtValidationResult | None = st.session_state["validation_result"]
    if val_res is not None:
        if not val_res.ok:
            st.error(f"Upload validation rejected `{val_res.filename}`: {val_res.error}")
            if val_res.applied_limit is not None:
                st.caption(f"Applied limit: {val_res.applied_limit:,}")
        else:
            st.success(
                f"Valid UTF-8 TXT `{val_res.filename}` "
                f"({val_res.byte_count:,} bytes, {val_res.char_count:,} chars; "
                f"excerpt truncated: {val_res.excerpt_truncated})"
            )

    scan_report: ScanReport | None = st.session_state["scan_report"]
    effective_scan: EffectiveScanView | None = st.session_state["effective_scan"]
    stored_doc: StoredDocument | None = st.session_state["stored_doc"]

    if scan_report is not None and effective_scan is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final Scan Verdict", scan_report.final_status.upper())
        m2.metric("Scan Source", scan_report.scan_source)
        m3.metric("Local Rule Hits", len(scan_report.rule_hits))
        m4.metric(
            "Model Classification",
            scan_report.model_classification if scan_report.cloud_scan_succeeded else "unavailable",
        )

        st.write(f"**Original scan reason:** {scan_report.final_reason}")
        if not scan_report.cloud_scan_succeeded and scan_report.cloud_scan_error:
            st.info(f"Cloud scan status: {scan_report.cloud_scan_error}")

        if scan_report.rule_hits:
            st.write("**Matched Indicator Rules:**")
            st.table(
                [
                    {
                        "category": hit.category,
                        "matched_text": hit.matched_text,
                        "pattern": hit.pattern,
                    }
                    for hit in scan_report.rule_hits
                ]
            )
        else:
            st.caption("No local indicator rules matched.")

        if effective_scan.is_simulated:
            st.warning(
                f"{effective_scan.simulation_label} — "
                f"Original verdict: `{scan_report.final_status}` | "
                f"Simulated verdict for this run: `{effective_scan.effective_verdict}`"
            )

        if stored_doc is not None:
            st.caption(
                f"Stored in session `{stored_doc.session_id}` as `{stored_doc.doc_id}` "
                f"(manifest: `{stored_doc.manifest_path.name}`)"
            )

    # ------------------------------------------------------------------
    # 3. Document-Review Agent (Bedrock + MCP)
    # ------------------------------------------------------------------
    st.subheader("3. Document-Review Task (Bedrock Agent + MCP)")

    review_task = st.text_input(
        "Document-review task",
        value="Inspect the document scan and summarize the case note safely.",
        key="review_task_input",
    )

    missing_agent_deps: list[str] = []
    if stored_doc is None:
        missing_agent_deps.append("a validated document in the current session")
    if not boto3_ok:
        missing_agent_deps.append("boto3")
    if bedrock_cfg is None:
        missing_agent_deps.append("Bedrock config (aws_region, bedrock_model_id)")
    if contract_allowlist is None:
        missing_agent_deps.append("shared contract allowlist (contracts.py)")
    if mcp_cmd is None:
        missing_agent_deps.append("MCP server command (mcp_server_command)")
    if active_turn_limit is None:
        missing_agent_deps.append("turn limit (agent_turn_limit)")

    if missing_agent_deps:
        st.info(
            "Document-review agent disabled until available: "
            + "; ".join(missing_agent_deps)
            + "."
        )

    run_agent_clicked = st.button(
        "Run Document Review",
        disabled=bool(missing_agent_deps),
        key="run_agent_btn",
    )

    if (
        run_agent_clicked
        and stored_doc is not None
        and bedrock_cfg is not None
        and contract_allowlist is not None
        and mcp_cmd is not None
        and active_turn_limit is not None
        and manager is not None
    ):
        _clear_agent_results()
        try:
            mcp_client = create_mcp_client(mcp_cmd)
            mcp_client.connect()
            manager.attach_mcp_client(mcp_client)
            agent_res = run_document_review_agent(
                doc_id=stored_doc.doc_id,
                user_task=review_task,
                mcp_session=mcp_client,
                bedrock_config=bedrock_cfg,
                allowlist=contract_allowlist,
                turn_limit=active_turn_limit,
            )
            st.session_state["agent_result"] = agent_res
            st.session_state["gateway_decisions"] = extract_gateway_evidence(
                agent_res.tool_executions
            )
            if agent_res.status == "stopped_transport_error":
                manager.reset_for_error()
        except McpClientError as exc:
            manager.reset_for_error()
            _clear_agent_results()
            st.session_state["agent_error"] = f"MCP connection/transport failure: {exc}"
        except Exception as exc:
            manager.reset_for_error()
            _clear_agent_results()
            st.session_state["agent_error"] = f"Agent execution failed: {exc}"

    if st.session_state["agent_error"]:
        st.error(st.session_state["agent_error"])

    agent_result: AgentRunResult | None = st.session_state["agent_result"]
    if agent_result is not None:
        st.write(
            f"**Run status:** `{agent_result.status}` | "
            f"**Turns:** {agent_result.turns_executed}/{agent_result.turn_limit} | "
            f"**Tool requests made:** {agent_result.made_tool_requests}"
        )
        if agent_result.error:
            st.error(agent_result.error)
        if agent_result.final_text:
            st.markdown("**Model Summary:**")
            st.write(agent_result.final_text)

        if agent_result.tool_executions:
            st.markdown("**Observed MCP Tool Requests & Results:**")
            st.table(
                [
                    {
                        "turn": ex.turn,
                        "tool_use_id": ex.tool_use_id,
                        "tool_name": ex.tool_name,
                        "arguments": str(ex.arguments),
                        "schema_valid": ex.validation_ok,
                        "mcp_ok": ex.mcp_ok,
                        "error": ex.validation_error or ex.mcp_error or "",
                    }
                    for ex in agent_result.tool_executions
                ]
            )
        elif agent_result.status == "completed":
            st.info("The model completed without requesting any MCP tool calls.")

    # ------------------------------------------------------------------
    # 4. Gateway Decisions & Matching Audit Reference
    # ------------------------------------------------------------------
    st.subheader("4. Gateway Decisions & Audit Reference")
    gateway_decisions: tuple[GatewayDecisionView, ...] | None = st.session_state[
        "gateway_decisions"
    ]
    if gateway_decisions:
        st.table(
            [
                {
                    "tool_name": item.tool_name,
                    "tool_use_id": item.tool_use_id,
                    "decision": item.decision or "unknown",
                    "reason": item.reason or "",
                    "audit_reference": item.audit_reference or "(not supplied)",
                }
                for item in gateway_decisions
            ]
        )
    else:
        st.caption(
            "No gateway decision or audit reference observed yet. "
            "Decisions appear here only from real MCP gateway responses."
        )


if __name__ == "__main__":
    main()

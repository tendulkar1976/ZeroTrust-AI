# ZeroTrust AI — Session Manifest Format (Member 1 -> Member 2 Handoff)

Each active user session creates one opaque directory under the configured `session_root`:

`<session_root>/<session_id>/`

- `manifest.json`: atomic JSON index written by `zeroai.session_store.SessionWorkspace`
- `documents/<doc_id>.txt`: validated UTF-8 document text
- `scans/<doc_id>.scan.json`: structured rule hits, raw Bedrock classification, cloud scan status, and final/simulated scan verdict

## `manifest.json` Schema (`manifest_version: 1`)

```json
{
  "manifest_version": 1,
  "session_id": "sess_a1b2c3d4e5f6a1b2c3d4e5f6",
  "principal_id": "<trusted-principal-id-from-seed-catalog>",
  "created_at": "2026-12-09T18:30:00Z",
  "active_doc_id": "doc_9f8e7d6c5b4a9f8e7d6c5b4a",
  "documents": {
    "doc_9f8e7d6c5b4a9f8e7d6c5b4a": {
      "doc_id": "doc_9f8e7d6c5b4a9f8e7d6c5b4a",
      "filename": "case_note.txt",
      "byte_count": 420,
      "char_count": 412,
      "text_path": "<session_root>/<session_id>/documents/doc_9f8e7d6c5b4a9f8e7d6c5b4a.txt",
      "scan_path": "<session_root>/<session_id>/scans/doc_9f8e7d6c5b4a9f8e7d6c5b4a.scan.json",
      "scan_status": "flagged",
      "effective_status": "flagged",
      "is_simulated": false,
      "updated_at": "2026-12-09T18:30:01Z"
    }
  }
}
```

Member 2's MCP server receives `session_id`, `principal_id`, and `manifest_path` (or `session_root`) from the trusted launcher so `scan_document(doc_id)` and `read_document(doc_id)` resolve `doc_id` strictly through `manifest.json`.

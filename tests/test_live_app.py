"""Tests for the zero-dependency live web demo app in examples/live_app.py."""

from __future__ import annotations

import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from examples.live_app import _LiveAppHandler


def _start_test_server() -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _LiveAppHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{port}"


def test_live_app_health_html_and_verify_endpoints() -> None:
    server, thread, base_url = _start_test_server()
    try:
        with urlopen(f"{base_url}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "citecheck-eval" in html

        with urlopen(f"{base_url}/api/health") as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"

        payload: dict[str, Any] = {
            "claim": "Acme Corp reported $12.5M on 2025-03-15.",
            "chunks": [
                {
                    "chunk_id": "q4-1",
                    "text": "Acme Corp reported $12.5 million on March 15, 2025.",
                }
            ],
            "citations": [{"chunk_id": "q4-1", "quote": "$12.5 million"}],
            "judge_mode": "demo",
        }
        req = Request(
            f"{base_url}/api/verify",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            assert resp.status == 200
            report = json.loads(resp.read().decode("utf-8"))
            assert report["passed"] is True
            assert report["grounding_score"] >= 0.85
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

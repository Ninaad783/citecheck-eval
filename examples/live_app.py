"""Interactive local web UI for live citation & grounding verification with citecheck-eval.

Run with:
    python examples/live_app.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from pydantic import BaseModel, Field

from citecheck_eval import (
    Citation,
    DeterministicCheckConfig,
    GeminiJudge,
    JudgeResult,
    SourceChunk,
    __version__,
    verify_citations,
)


class _VerifyRequest(BaseModel):
    claim: str
    chunks: list[SourceChunk]
    citations: list[Citation] = Field(default_factory=list)
    config: DeterministicCheckConfig = Field(default_factory=DeterministicCheckConfig)
    judge_mode: str = Field(default="none")
    gemini_model: str = Field(default="gemini-2.5-flash")
    gemini_api_key: str | None = Field(default=None)


def _heuristic_demo_judge(claim: str, cited_chunks: list[SourceChunk]) -> JudgeResult:
    """Lightweight offline demo judge based on content-token overlap."""
    if not cited_chunks:
        return JudgeResult(
            faithful=False,
            score=0.0,
            rationale="No valid cited source chunks provided.",
            unsupported_claims=[claim],
            judge_name="demo_overlap_judge",
        )

    stopwords = {
        "the",
        "a",
        "an",
        "in",
        "on",
        "at",
        "by",
        "for",
        "from",
        "of",
        "to",
        "with",
        "and",
        "or",
        "is",
        "was",
        "were",
        "are",
        "be",
        "that",
        "this",
        "it",
        "as",
    }
    claim_tokens = {
        tok.strip(".,;:!?\"'()[]").lower()
        for tok in claim.split()
        if len(tok.strip(".,;:!?\"'()[]")) > 2
        and not any(ch.isdigit() for ch in tok)
    } - stopwords
    source_text = " ".join(chunk.text.lower() for chunk in cited_chunks)

    if not claim_tokens:
        return JudgeResult(
            faithful=True,
            score=1.0,
            rationale="No substantive unsupported tokens detected.",
            judge_name="demo_overlap_judge",
        )

    matched = [tok for tok in sorted(claim_tokens) if tok in source_text]
    missing = [tok for tok in sorted(claim_tokens) if tok not in source_text]
    ratio = round(len(matched) / len(claim_tokens), 4)
    faithful = ratio >= 0.7
    rationale = (
        f"Matched {len(matched)}/{len(claim_tokens)} key claim tokens in cited chunks."
        if faithful
        else f"Only {len(matched)}/{len(claim_tokens)} key tokens found; missing: {missing[:5]}."
    )
    return JudgeResult(
        faithful=faithful,
        score=ratio,
        rationale=rationale,
        unsupported_claims=[] if faithful else [f"Unmatched terms: {', '.join(missing[:6])}"],
        judge_name="demo_overlap_judge",
    )


def _gemini_status() -> dict[str, Any]:
    try:
        installed = (
            importlib.util.find_spec("google") is not None
            and importlib.util.find_spec("google.genai") is not None
        )
    except ModuleNotFoundError:
        installed = False
    env_configured = bool(
        os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    )
    return {
        "status": "ok",
        "version": __version__,
        "gemini_installed": installed,
        "gemini_env_configured": env_configured,
    }


_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>citecheck-eval · Live Citation & Grounding Verifier</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #121932;
      --panel-2: #182142;
      --border: #27335e;
      --text: #e8ecf8;
      --muted: #9aa7cc;
      --accent: #6366f1;
      --accent-hover: #7c7ff5;
      --pass: #10b981;
      --pass-bg: rgba(16, 185, 129, 0.14);
      --fail: #ef4444;
      --fail-bg: rgba(239, 68, 68, 0.14);
      --warn: #f59e0b;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: var(--sans);
      background: radial-gradient(circle at top right, #18234a, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
      line-height: 1.5;
    }
    header {
      border-bottom: 1px solid var(--border);
      padding: 16px 28px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      background: rgba(11, 16, 32, 0.85);
      backdrop-filter: blur(8px);
      position: sticky;
      top: 0;
      z-index: 10;
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .logo {
      width: 34px; height: 34px; border-radius: 9px;
      background: linear-gradient(135deg, #6366f1, #22d3ee);
      display: grid; place-items: center; font-weight: 800; color: #0b1020;
    }
    .brand h1 { margin: 0; font-size: 1.05rem; letter-spacing: -0.01em; }
    .brand p { margin: 0; font-size: 0.82rem; color: var(--muted); }
    .presets { display: flex; flex-wrap: wrap; gap: 8px; }
    button {
      cursor: pointer;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--text);
      padding: 8px 12px;
      border-radius: 8px;
      font-size: 0.84rem;
      font-weight: 500;
      transition: all 0.15s ease;
    }
    button:hover { border-color: var(--accent); background: #1e2952; }
    button.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: white;
      font-weight: 600;
      padding: 10px 18px;
      font-size: 0.92rem;
    }
    button.primary:hover { background: var(--accent-hover); }
    button.primary:disabled { opacity: 0.6; cursor: wait; }
    main {
      max-width: 1320px;
      margin: 0 auto;
      padding: 24px;
      display: grid;
      grid-template-columns: 1.05fr 0.95fr;
      gap: 22px;
    }
    @media (max-width: 980px) {
      main { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .card h2 {
      margin: 0;
      font-size: 0.96rem;
      font-weight: 600;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    label {
      display: block;
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--muted);
      margin-bottom: 6px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    textarea, input, select {
      width: 100%;
      background: #0c1226;
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 8px;
      padding: 10px 12px;
      font-family: var(--mono);
      font-size: 0.84rem;
    }
    textarea:focus, input:focus, select:focus {
      outline: none;
      border-color: var(--accent);
    }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    .checks-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
    }
    .chk {
      display: flex;
      align-items: center;
      gap: 8px;
      background: #0c1226;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
      font-size: 0.82rem;
      cursor: pointer;
    }
    .chk input { width: auto; margin: 0; accent-color: var(--accent); }
    .status-banner {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 14px 16px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: #0c1226;
    }
    .status-banner.pass { border-color: var(--pass); background: var(--pass-bg); }
    .status-banner.fail { border-color: var(--fail); background: var(--fail-bg); }
    .badge {
      display: inline-block;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 700;
      font-family: var(--mono);
    }
    .badge.pass { background: var(--pass); color: #052e1c; }
    .badge.fail { background: var(--fail); color: #fff; }
    .badge.code { background: #26325b; color: #c7d2fe; }
    .score-big { font-size: 1.55rem; font-weight: 800; font-family: var(--mono); }
    .issue-item {
      border: 1px solid rgba(239, 68, 68, 0.35);
      background: rgba(239, 68, 68, 0.08);
      border-radius: 9px;
      padding: 10px 12px;
      font-size: 0.85rem;
    }
    .issue-meta {
      margin-top: 6px;
      font-family: var(--mono);
      font-size: 0.78rem;
      color: var(--muted);
      word-break: break-word;
    }
    pre {
      margin: 0;
      background: #090e1d;
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 12px;
      overflow-x: auto;
      font-family: var(--mono);
      font-size: 0.78rem;
      color: #cbd5f5;
    }
    .hint { font-size: 0.78rem; color: var(--muted); }
    .hidden { display: none; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="logo">C✓</div>
      <div>
        <h1>citecheck-eval · Live Playground</h1>
        <p id="envStatus">Loading runtime status...</p>
      </div>
    </div>
    <div class="presets">
      <button type="button" onclick="loadPreset('grounded')">Preset: Grounded Pass</button>
      <button type="button" onclick="loadPreset('numeric')">
        Preset: Numeric &amp; Quote Fail
      </button>
      <button type="button" onclick="loadPreset('missing')">Preset: Missing Chunk ID</button>
      <button type="button" onclick="loadPreset('entity')">Preset: Entity &amp; Date Fail</button>
    </div>
  </header>

  <main>
    <section class="card">
      <h2>1. Inputs &amp; Verification Config</h2>

      <div>
        <label for="claimInput">LLM Claim / Output</label>
        <textarea id="claimInput" rows="3"></textarea>
      </div>

      <div>
        <label for="chunksInput">Retrieved Source Chunks (JSON Array)</label>
        <textarea id="chunksInput" rows="7"></textarea>
      </div>

      <div>
        <label for="citationsInput">Attached Citations (JSON Array)</label>
        <textarea id="citationsInput" rows="5"></textarea>
      </div>

      <div>
        <label>Deterministic Checks (Zero API Cost)</label>
        <div class="checks-grid">
          <label class="chk">
            <input type="checkbox" id="chkCitations" checked />Require Citations
          </label>
          <label class="chk">
            <input type="checkbox" id="chkQuotes" checked />Verify Quotes
          </label>
          <label class="chk">
            <input type="checkbox" id="chkSpans" checked />Verify Spans
          </label>
          <label class="chk">
            <input type="checkbox" id="chkNumbers" checked />Numeric Consistency
          </label>
          <label class="chk">
            <input type="checkbox" id="chkDates" checked />Date Consistency
          </label>
          <label class="chk">
            <input type="checkbox" id="chkEntities" checked />Entity Consistency
          </label>
        </div>
      </div>

      <div class="row">
        <div>
          <label for="judgeMode">Faithfulness Judge</label>
          <select id="judgeMode" onchange="toggleGeminiFields()">
            <option value="none">None (Deterministic Only)</option>
            <option value="demo">Demo Overlap Judge (Offline)</option>
            <option value="gemini">Gemini LLM-as-a-Judge</option>
          </select>
        </div>
        <div id="geminiModelWrap" class="hidden">
          <label for="geminiModel">Gemini Model</label>
          <input id="geminiModel" value="gemini-2.5-flash" />
        </div>
      </div>

      <div id="geminiKeyWrap" class="hidden">
        <label for="geminiKey">Gemini API Key (optional if GEMINI_API_KEY env var is set)</label>
        <input id="geminiKey" type="password" placeholder="AIza... (kept in memory only)" />
      </div>

      <button id="runBtn" class="primary" type="button" onclick="runVerify()">
        Run Verification
      </button>
    </section>

    <section class="card">
      <h2>2. Live Verification Report</h2>

      <div id="statusBanner" class="status-banner">
        <div>
          <span id="statusBadge" class="badge code">READY</span>
          <div id="summaryText" class="hint" style="margin-top:6px;">
            Click "Run Verification" to evaluate.
          </div>
        </div>
        <div class="score-big" id="scoreValue">—</div>
      </div>

      <div>
        <label>Detected Issues</label>
        <div id="issuesList" style="display:flex;flex-direction:column;gap:8px;">
          <div class="hint">No run yet.</div>
        </div>
      </div>

      <div id="judgeBox" class="hidden">
        <label>Judge Evaluation</label>
        <pre id="judgeJson"></pre>
      </div>

      <div>
        <label>Raw EvalReport JSON</label>
        <pre id="reportJson">{}</pre>
      </div>
    </section>
  </main>

  <script>
    const PRESETS = {
      grounded: {
        claim: "Acme Corp earned $12.5M on 2025-03-15, an 18% increase.",
        chunks: [
          {
            chunk_id: "q4-1",
            source_id: "earnings-2025.pdf",
            text: "Acme Corp reported $12.5 million in revenue on March 15, 2025, up 18% YoY."
          }
        ],
        citations: [
          { chunk_id: "q4-1", quote: "$12.5 million in revenue" }
        ]
      },
      numeric: {
        claim: "Acme Corp earned $99M on March 15, 2025, up 45% YoY.",
        chunks: [
          {
            chunk_id: "q4-1",
            source_id: "earnings-2025.pdf",
            text: "Acme Corp reported $12.5 million in revenue on March 15, 2025, up 18% YoY."
          }
        ],
        citations: [
          { chunk_id: "q4-1", quote: "$99 million in revenue" }
        ]
      },
      missing: {
        claim: "Enterprise customer retention reached 94% across North America.",
        chunks: [
          {
            chunk_id: "doc1-p2",
            text: "Enterprise customer retention reached 94% across North America."
          }
        ],
        citations: [
          { chunk_id: "hallucinated-chunk-99" }
        ]
      },
      entity: {
        claim: "Beta Labs achieved GDPR compliance on June 10, 2025.",
        chunks: [
          {
            chunk_id: "sec-1",
            text: "Acme Corp achieved SOC2 compliance on March 15, 2025 in the United States."
          }
        ],
        citations: [
          { chunk_id: "sec-1" }
        ]
      }
    };

    function loadPreset(name) {
      const p = PRESETS[name];
      document.getElementById("claimInput").value = p.claim;
      document.getElementById("chunksInput").value = JSON.stringify(p.chunks, null, 2);
      document.getElementById("citationsInput").value = JSON.stringify(p.citations, null, 2);
      runVerify();
    }

    function toggleGeminiFields() {
      const isGemini = document.getElementById("judgeMode").value === "gemini";
      document.getElementById("geminiModelWrap").classList.toggle("hidden", !isGemini);
      document.getElementById("geminiKeyWrap").classList.toggle("hidden", !isGemini);
    }

    function escapeHtml(text) {
      return String(text)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    async function loadHealth() {
      try {
        const res = await fetch("/api/health");
        const data = await res.json();
        const geminiText = data.gemini_installed
          ? (data.gemini_env_configured
              ? "Gemini ready (env key detected)"
              : "Gemini installed (enter key or set GEMINI_API_KEY)")
          : "Gemini extra not installed (deterministic + offline judge ready)";
        document.getElementById("envStatus").textContent =
          `v${data.version} · ${geminiText}`;
      } catch (e) {
        document.getElementById("envStatus").textContent = "Server disconnected";
      }
    }

    async function runVerify() {
      const btn = document.getElementById("runBtn");
      btn.disabled = true;
      btn.textContent = "Verifying...";

      try {
        const chunks = JSON.parse(document.getElementById("chunksInput").value || "[]");
        const citations = JSON.parse(document.getElementById("citationsInput").value || "[]");
        const payload = {
          claim: document.getElementById("claimInput").value,
          chunks,
          citations,
          config: {
            require_citations: document.getElementById("chkCitations").checked,
            check_quotes: document.getElementById("chkQuotes").checked,
            check_spans: document.getElementById("chkSpans").checked,
            check_numbers: document.getElementById("chkNumbers").checked,
            check_dates: document.getElementById("chkDates").checked,
            check_entities: document.getElementById("chkEntities").checked
          },
          judge_mode: document.getElementById("judgeMode").value,
          gemini_model: document.getElementById("geminiModel").value,
          gemini_api_key: document.getElementById("geminiKey").value || null
        };

        const res = await fetch("/api/verify", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || "Verification request failed");
        }
        renderReport(data);
      } catch (err) {
        document.getElementById("statusBanner").className = "status-banner fail";
        document.getElementById("statusBadge").className = "badge fail";
        document.getElementById("statusBadge").textContent = "ERROR";
        document.getElementById("summaryText").textContent = err.message;
        document.getElementById("scoreValue").textContent = "—";
        document.getElementById("issuesList").innerHTML =
          `<div class="issue-item">${escapeHtml(err.message)}</div>`;
      } finally {
        btn.disabled = false;
        btn.textContent = "Run Verification";
      }
    }

    function renderReport(report) {
      const banner = document.getElementById("statusBanner");
      const badge = document.getElementById("statusBadge");
      banner.className = "status-banner " + (report.passed ? "pass" : "fail");
      badge.className = "badge " + (report.passed ? "pass" : "fail");
      badge.textContent = report.passed ? "PASSED" : "FAILED";
      document.getElementById("summaryText").textContent = report.summary;
      document.getElementById("scoreValue").textContent =
        Number(report.grounding_score).toFixed(2);

      const issuesEl = document.getElementById("issuesList");
      if (!report.issues || report.issues.length === 0) {
        issuesEl.innerHTML =
          '<div class="hint" style="color:var(--pass);">Zero deterministic issues detected.</div>';
      } else {
        issuesEl.innerHTML = report.issues.map(issue => {
          const obs = issue.observed !== null && issue.observed !== undefined
            ? `observed=${JSON.stringify(issue.observed)}`
            : null;
          const exp = issue.expected !== null && issue.expected !== undefined
            ? `expected=${JSON.stringify(issue.expected)}`
            : null;
          const meta = [
            issue.chunk_id ? `chunk=${issue.chunk_id}` : null,
            obs,
            exp
          ].filter(Boolean).join(" | ");
          const metaHtml = meta
            ? `<div class="issue-meta">${escapeHtml(meta)}</div>`
            : "";
          return `
            <div class="issue-item">
              <span class="badge code">${escapeHtml(issue.code)}</span>
              <span style="margin-left:8px;">${escapeHtml(issue.message)}</span>
              ${metaHtml}
            </div>
          `;
        }).join("");
      }

      const firstResult = report.results && report.results[0] ? report.results[0] : null;
      const firstJudge = firstResult ? firstResult.judge_result : null;
      const judgeBox = document.getElementById("judgeBox");
      if (firstJudge) {
        judgeBox.classList.remove("hidden");
        document.getElementById("judgeJson").textContent = JSON.stringify(firstJudge, null, 2);
      } else {
        judgeBox.classList.add("hidden");
      }

      document.getElementById("reportJson").textContent = JSON.stringify(report, null, 2);
    }

    loadHealth();
    loadPreset("grounded");
  </script>
</body>
</html>
"""


class _LiveAppHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the interactive demo UI and JSON verification endpoint."""

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            body = _HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/api/health":
            self._send_json(HTTPStatus.OK, _gemini_status())
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/api/verify":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            req = _VerifyRequest.model_validate_json(raw_body)

            judge: Any = None
            if req.judge_mode == "demo":
                judge = _heuristic_demo_judge
            elif req.judge_mode == "gemini":
                judge = GeminiJudge(
                    model=req.gemini_model,
                    api_key=req.gemini_api_key,
                )

            report = verify_citations(
                req.claim,
                req.chunks,
                citations=req.citations,
                judge=judge,
                config=req.config,
            )
            self._send_json(HTTPStatus.OK, report.model_dump())
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def main() -> None:
    """Launch the local live citecheck-eval web playground."""
    parser = argparse.ArgumentParser(description="Run the live citecheck-eval web demo.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind.")
    parser.add_argument("--port", type=int, default=8765, help="Port to listen on.")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser.",
    )
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), _LiveAppHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"citecheck-eval live demo running at {url} (Ctrl+C to stop)")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down live demo server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

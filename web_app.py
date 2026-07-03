from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from healthassist.agents import HealthAssistOrchestrator
from healthassist.knowledge import load_knowledge_base, load_medication_cautions
from healthassist.llm import build_llm_provider
from healthassist.rag import LocalRAGIndex


HOST = "127.0.0.1"
PORT = 8501


def build_orchestrator() -> HealthAssistOrchestrator:
    return HealthAssistOrchestrator(
        rag_index=LocalRAGIndex.from_documents(load_knowledge_base()),
        medication_cautions=load_medication_cautions(),
        llm_provider=build_llm_provider(),
    )


ORCHESTRATOR = build_orchestrator()


class HealthAssistHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/index.html"}:
            self._send_text(INDEX_HTML, "text/html")
            return
        if parsed.path == "/health":
            self._send_json({"status": "ok", "service": "HealthAssist AI"})
            return
        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/ask":
            self.send_error(404, "Not found")
            return

        try:
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            payload = json.loads(body.decode("utf-8"))
            question = str(payload.get("question", "")).strip()
            patient_context = payload.get("patient_context") or {}
            voice_transcript = str(payload.get("voice_transcript", "")).strip()
            image_observations = str(payload.get("image_observations", "")).strip()
            if not question:
                self._send_json({"error": "Question is required"}, status=400)
                return

            result = ORCHESTRATOR.run(
                question,
                patient_context,
                voice_transcript=voice_transcript,
                image_observations=image_observations,
            )
            self._send_json(
                {
                    "answer": result.answer,
                    "urgency": {
                        "level": result.urgency.level,
                        "reason": result.urgency.reason,
                        "red_flags": result.urgency.red_flags,
                    },
                    "sources": [source.__dict__ for source in result.sources],
                    "medication_notes": result.medication_notes,
                    "clinician_handoff": result.clinician_handoff,
                    "agent_trace": result.agent_trace,
                    "voice_transcript": result.voice_transcript,
                    "image_observations": result.image_observations,
                }
            )
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON"}, status=400)

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_json(self, payload: dict[str, object], status: int = 200) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_text(self, payload: str, content_type: str, status: int = 200) -> None:
        encoded = payload.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


INDEX_HTML = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>HealthAssist AI</title>
  <style>
    :root {
      --bg: #f5f7fb;
      --panel: #ffffff;
      --ink: #101828;
      --muted: #667085;
      --line: #d0d5dd;
      --blue: #175cd3;
      --green: #027a48;
      --amber: #b54708;
      --red: #b42318;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: Inter, Segoe UI, Arial, sans-serif;
      letter-spacing: 0;
    }
    header {
      background: #ffffff;
      border-bottom: 1px solid var(--line);
      padding: 18px 28px;
      position: sticky;
      top: 0;
      z-index: 2;
    }
    h1 {
      font-size: 28px;
      line-height: 1.15;
      margin: 0 0 4px;
    }
    .subtitle {
      color: var(--muted);
      margin: 0;
      max-width: 960px;
    }
    main {
      display: grid;
      gap: 18px;
      grid-template-columns: minmax(0, 1.6fr) minmax(300px, 0.8fr);
      padding: 20px 28px 36px;
    }
    section, aside, .card {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }
    section, aside { padding: 18px; }
    label {
      color: #344054;
      display: block;
      font-size: 13px;
      font-weight: 650;
      margin: 12px 0 6px;
    }
    input, textarea, select {
      border: 1px solid var(--line);
      border-radius: 6px;
      font: inherit;
      padding: 10px 11px;
      width: 100%;
    }
    textarea { min-height: 108px; resize: vertical; }
    button {
      align-items: center;
      background: var(--blue);
      border: 0;
      border-radius: 6px;
      color: white;
      cursor: pointer;
      display: inline-flex;
      font: inherit;
      font-weight: 700;
      gap: 8px;
      justify-content: center;
      margin-top: 12px;
      min-height: 42px;
      padding: 10px 14px;
      width: 100%;
    }
    button.secondary {
      background: #eef4ff;
      color: var(--blue);
      border: 1px solid #b2ccff;
      margin-top: 8px;
    }
    .grid {
      display: grid;
      gap: 14px;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      margin-top: 16px;
    }
    .card { padding: 14px; }
    .card h3, section h2, aside h2 {
      font-size: 16px;
      margin: 0 0 10px;
    }
    .pill {
      border-radius: 999px;
      color: white;
      display: inline-block;
      font-size: 12px;
      font-weight: 800;
      padding: 4px 9px;
      text-transform: uppercase;
    }
    .routine { background: var(--green); }
    .urgent { background: var(--amber); }
    .emergency { background: var(--red); }
    .answer {
      background: #f8fbff;
      border-left: 4px solid #2e90fa;
      border-radius: 6px;
      line-height: 1.55;
      margin-top: 16px;
      padding: 14px;
      white-space: pre-wrap;
    }
    .source, .trace {
      border-top: 1px solid var(--line);
      padding: 10px 0;
    }
    .source:first-child, .trace:first-child { border-top: 0; }
    .muted { color: var(--muted); font-size: 13px; }
    pre {
      background: #101828;
      border-radius: 8px;
      color: #f2f4f7;
      line-height: 1.5;
      overflow: auto;
      padding: 12px;
      white-space: pre-wrap;
    }
    @media (max-width: 900px) {
      main { grid-template-columns: 1fr; padding: 14px; }
      .grid { grid-template-columns: 1fr; }
      header { padding: 16px 14px; }
    }
  </style>
</head>
<body>
  <header>
    <h1>HealthAssist AI</h1>
    <p class="subtitle">Agentic healthcare assistant with local RAG, triage safety, medication cautions, browser voice input, and clinician handoff summaries.</p>
  </header>
  <main>
    <section>
      <h2>Assistant</h2>
      <label for="question">Patient question</label>
      <textarea id="question">My father has chest pain and sweating. What should we do?</textarea>
      <button id="askBtn">Run Agent Workflow</button>
      <button class="secondary" id="listenBtn">Start Voice Input</button>
      <button class="secondary" id="speakBtn">Speak Last Answer</button>
      <button class="secondary" id="sampleBtn">Use Diabetes Demo Prompt</button>
      <div id="result"></div>
    </section>
    <aside>
      <h2>Patient Context</h2>
      <label for="age">Age</label>
      <input id="age" type="number" min="0" max="120" value="34" />
      <label for="conditions">Known conditions</label>
      <input id="conditions" placeholder="diabetes, asthma, kidney disease" />
      <label for="medications">Current medications</label>
      <input id="medications" placeholder="metformin, ibuprofen" />
      <label for="duration">Duration</label>
      <input id="duration" placeholder="2 days" />
      <label for="severity">Severity</label>
      <select id="severity">
        <option>mild</option>
        <option selected>moderate</option>
        <option>severe</option>
      </select>
      <label for="imageObservations">Image observations</label>
      <textarea id="imageObservations" placeholder="Paste notes from a clinician, Groq vision run, or patient-uploaded photo review."></textarea>
    </aside>
  </main>
  <script>
    const resultEl = document.getElementById("result");
    const questionEl = document.getElementById("question");
    let lastAnswer = "";
    document.getElementById("sampleBtn").addEventListener("click", () => {
      questionEl.value = "I have increased thirst, frequent urination, and fatigue. What should I ask my doctor?";
    });
    document.getElementById("askBtn").addEventListener("click", ask);
    document.getElementById("listenBtn").addEventListener("click", listen);
    document.getElementById("speakBtn").addEventListener("click", speak);

    async function ask() {
      resultEl.innerHTML = '<p class="muted">Running router, safety, RAG, medication, and handoff agents...</p>';
      const payload = {
        question: questionEl.value,
        patient_context: {
          age: document.getElementById("age").value,
          known_conditions: document.getElementById("conditions").value,
          medications: document.getElementById("medications").value,
          duration: document.getElementById("duration").value,
          severity: document.getElementById("severity").value
        },
        voice_transcript: questionEl.value,
        image_observations: document.getElementById("imageObservations").value
      };
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await response.json();
      if (!response.ok) {
        resultEl.innerHTML = `<p>${escapeHtml(data.error || "Request failed")}</p>`;
        return;
      }
      render(data);
    }

    function render(data) {
      lastAnswer = data.answer || "";
      const sources = data.sources.map(source => `
        <div class="source">
          <strong>${escapeHtml(source.title)}</strong>
          <div class="muted">Score ${source.score.toFixed(2)} | ${escapeHtml(source.category)}</div>
          <p>${escapeHtml(source.excerpt)}</p>
        </div>`).join("");
      const trace = data.agent_trace.map(step => `<div class="trace">${escapeHtml(step)}</div>`).join("");
      const media = [data.voice_transcript && `Voice: ${data.voice_transcript}`, data.image_observations && `Image: ${data.image_observations}`].filter(Boolean).join("\n");
      resultEl.innerHTML = `
        <div class="grid">
          <div class="card"><h3>Risk</h3><span class="pill ${data.urgency.level}">${data.urgency.level}</span><p class="muted">${escapeHtml(data.urgency.reason)}</p></div>
          <div class="card"><h3>Sources</h3><strong>${data.sources.length}</strong><p class="muted">Retrieved RAG chunks</p></div>
          <div class="card"><h3>Agents</h3><strong>${data.agent_trace.length}</strong><p class="muted">Workflow steps</p></div>
        </div>
        <div class="answer">${escapeHtml(data.answer)}</div>
        <div class="grid">
          <div class="card"><h3>Retrieved Evidence</h3>${sources || '<p class="muted">No sources found.</p>'}</div>
          <div class="card"><h3>Clinician Handoff</h3><pre>${escapeHtml(data.clinician_handoff)}</pre></div>
          <div class="card"><h3>Agent Trace</h3>${trace}</div>
          <div class="card"><h3>Media Intake</h3><pre>${escapeHtml(media || "No media context provided.")}</pre></div>
        </div>`;
    }

    function listen() {
      const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!Recognition) {
        resultEl.innerHTML = '<p class="muted">Browser speech recognition is not available here.</p>';
        return;
      }
      const recognition = new Recognition();
      recognition.lang = "en-US";
      recognition.interimResults = false;
      recognition.onresult = event => {
        questionEl.value = event.results[0][0].transcript;
      };
      recognition.start();
    }

    function speak() {
      if (!lastAnswer || !window.speechSynthesis) {
        return;
      }
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(new SpeechSynthesisUtterance(lastAnswer));
    }

    function escapeHtml(value) {
      return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }
  </script>
</body>
</html>
"""


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), HealthAssistHandler)
    print(f"HealthAssist AI running at http://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()

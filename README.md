# HealthAssist AI

An agentic healthcare assistant demo that combines Retrieval-Augmented Generation (RAG), safety-aware routing, patient intake, medication checks, and care-plan generation.

HealthAssist AI is built to demonstrate practical business value, intermediate technical complexity, agent orchestration, and a clean demo experience without requiring paid API keys.

## Problem Statement

Patients often search symptoms online, misunderstand medical documents, and arrive at appointments without a clear summary of their concerns. Clinics also spend staff time collecting repetitive intake details.

HealthAssist AI provides a guided, safety-aware assistant that:

- Answers healthcare questions from a curated knowledge base using RAG.
- Detects urgent red flags and recommends emergency care when appropriate.
- Produces appointment-ready summaries for clinicians.
- Checks common medication cautions from local reference data.
- Creates simple, non-diagnostic next-step guidance.

> HealthAssist AI is educational software. It does not diagnose, prescribe, or replace medical professionals.

## Features

- Agentic workflow: intake, RAG, triage, medication, care-plan, and handoff agents.
- Local RAG retrieval using TF-IDF cosine similarity over curated healthcare documents.
- Optional LLM backends inspired by the reference repos: local Ollama, Groq chat models, or HuggingFace Inference API.
- Voice intake options: browser speech recognition in the standard web demo, Groq Whisper transcription in Streamlit when configured, and optional gTTS/ElevenLabs answer audio.
- Safety guardrails: emergency red-flag detection and clear medical disclaimers.
- Streamlit dashboard with chat, risk panel, retrieved sources, and clinician summary.
- Source traceability with retrieved knowledge chunks and agent traces.
- Sample knowledge base for diabetes, hypertension, asthma, fever, dehydration, mental health, skin/photo intake, voice intake, and medication safety.

## Architecture

```text
User question + optional patient context
          |
          v
   Agent Orchestrator
   |       |        |
   |       |        +--> Safety/Triage Agent -> urgency level + red flags
   |       +-----------> Medication Agent -> caution lookup
   +-------------------> RAG Agent -> retrieve relevant knowledge chunks
          |
          v
   Care Plan Agent -> answer, next steps, sources, media notes, clinician handoff
          |
          v
   Streamlit Demo UI
```

## Quick Start

```bash
python web_app.py
```

Then open:

```text
http://127.0.0.1:8501
```

This default web demo uses only the Python standard library plus the project code.

## Optional Streamlit UI

If your Python environment supports Streamlit dependencies:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Documentation

For a fuller walkthrough of setup, usage, architecture, and troubleshooting, see:

- [docs/USER_GUIDE.md](docs/USER_GUIDE.md)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md)
- [docs/PRESENTATION.md](docs/PRESENTATION.md)

## Demo Questions

Try these in the app:

- "I have increased thirst, frequent urination, and fatigue. What should I ask my doctor?"
- "My father has chest pain and sweating. What should we do?"
- "Can I take ibuprofen if I have kidney disease?"
- "How should an asthma patient prepare for a clinic visit?"
- "I have fever, dry mouth, and dizziness after vomiting."

## Optional AI Backends

The default demo uses local retrieval and structured answer generation so it works offline. Set `HEALTHASSIST_LLM_PROVIDER` or use the Streamlit backend selector for generated final responses:

- `structured`: deterministic local response, no API key.
- `ollama`: local Ollama endpoint. Optional env vars: `OLLAMA_MODEL`, `OLLAMA_BASE_URL`.
- `groq`: Groq chat completions. Required env var: `GROQ_API_KEY`; optional `GROQ_MODEL`.
- `huggingface`: HuggingFace Inference API. Required env var: `HUGGINGFACEHUB_API_TOKEN`; optional `HF_MODEL`.

Optional voice and vision features:

- Groq transcription: `GROQ_API_KEY`, optional `GROQ_STT_MODEL`.
- Groq vision: `GROQ_API_KEY`, optional `GROQ_VISION_MODEL`.
- gTTS answer audio: install `gtts`.
- ElevenLabs answer audio: `ELEVEN_API_KEY` or `ELEVENLABS_API_KEY`.
-  Vision intake: Streamlit image upload with optional Groq vision analysis, threaded into RAG, safety checks, answer generation, and clinician handoff.
## Project Structure

```text
HealthAssist_AI/
├── app.py
├── requirements.txt
├── healthassist/
│   ├── agents.py
│   ├── knowledge.py
│   ├── llm.py
│   ├── models.py
│   ├── rag.py
│   └── safety.py
├── data/
│   ├── knowledge_base.json
│   └── medication_cautions.json
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DEMO_SCRIPT.md
│   └── PRESENTATION.md
└── tests/
    └── test_agents.py
```

## Responsible AI Notes

- The system uses conservative escalation for red-flag symptoms.
- Answers include sources from the local knowledge base.
- It avoids diagnosis and prescription language.
- It encourages professional care and emergency services for urgent scenarios.

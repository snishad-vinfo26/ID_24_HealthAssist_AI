# HealthAssist AI User Guide

## Overview

HealthAssist AI is a local, safety-aware healthcare assistant demo. It combines:

- a retrieval-augmented generation (RAG) workflow over a curated knowledge base
- a simple urgency classifier for emergency, urgent, and routine situations
- medication caution checks from local reference data
- a clinician-style handoff summary for patient intake and follow-up

The app is designed for demonstration, education, and prototyping. It is not a medical diagnosis tool and should not replace professional care.

## What the Application Does

The app helps users:

- ask health-related questions in plain language
- receive grounded guidance based on local knowledge documents
- see urgency levels and red-flag signals
- review medication cautions from local data
- get a structured summary suitable for a clinician handoff

## Main Features

- Local RAG retrieval using TF-IDF similarity
- Rule-based urgency assessment
- Medication caution lookup
- Patient-context-aware response generation
- Simple browser-based demo UI
- Modular architecture for future expansion

## Prerequisites

Make sure you have:

- Python 3.9 or later
- pip
- PowerShell, Command Prompt, or a terminal environment

## Installation

From the project root:

```powershell
python -m venv .venv
.
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Then activate the environment again.

## Running the App

### Option 1: Built-in local demo server

```powershell
python web_app.py
```

Then open:

```text
http://127.0.0.1:8501
```

### Option 2: Streamlit UI

```powershell
streamlit run app.py
```

Then open the local URL shown by Streamlit.

## Using the App

The user interface lets you provide:

- a question or symptom scenario
- optional patient context such as age, known conditions, medications, duration, and severity

Example prompts:

- I have increased thirst, frequent urination, and fatigue. What should I ask my doctor?
- My father has chest pain and sweating. What should we do?
- Can I take ibuprofen if I have kidney disease?
- How should an asthma patient prepare for a clinic visit?

The app will return:

- an answer tailored to the question and context
- an urgency classification
- evidence snippets from the local knowledge base
- medication caution notes when relevant
- a clinician-style handoff summary

## Project Structure

```text
HealthAssist_AI/
├── app.py
├── web_app.py
├── requirements.txt
├── README.md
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
│   ├── PRESENTATION.md
│   └── USER_GUIDE.md
└── tests/
    └── test_agents.py
```

## Core Modules

- healthassist/agents.py: orchestrates the workflow across safety, retrieval, medication, care plan, and handoff agents
- healthassist/knowledge.py: loads local knowledge and medication data
- healthassist/rag.py: performs local TF-IDF retrieval
- healthassist/safety.py: evaluates urgency and red flags
- healthassist/models.py: defines data structures for results and retrieved evidence
- app.py and web_app.py: user interfaces for interacting with the system

## Workflow Overview

When a question is submitted, the app:

1. receives the user question and optional context
2. assesses urgency and safety risk
3. retrieves relevant evidence from the local knowledge base
4. checks medication cautions from local reference data
5. creates a safety-aware answer and clinician handoff summary

## Testing

Run the test suite with:

```powershell
pytest -q
```

## Troubleshooting

### Virtual environment activation is blocked

If PowerShell returns an execution policy error, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### Module not found errors

Make sure the environment is activated and dependencies are installed:

```powershell
python -m pip install -r requirements.txt
```

### Port already in use

If port 8501 is already occupied, stop the other process or change the port in the app configuration.

## Responsible Use

This project is educational and demo-oriented. It does not diagnose disease, prescribe medication, or replace a qualified healthcare professional. It should be used only as a support tool with clear safety disclaimers.

## Future Improvements

Possible next steps include:

- adding a real vector database such as FAISS or pgvector
- integrating an LLM provider for richer answer generation
- adding PDF or document upload support
- introducing authentication and audit logging
- connecting the workflow to an EHR or booking system

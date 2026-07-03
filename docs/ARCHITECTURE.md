# Architecture

HealthAssist AI uses a modular agent workflow. The demo runs locally, but each module maps cleanly to a production service.

## Components

- `SafetyAgent`: classifies the query as routine, urgent, or emergency using conservative red-flag rules.
- `RAGAgent`: retrieves relevant knowledge-base passages with TF-IDF vector search.
- `MedicationAgent`: checks local medication caution data.
- `CarePlanAgent`: composes a non-diagnostic, safety-aware response.
- `HandoffAgent`: generates a clinician-ready summary.
- `Streamlit UI`: demonstrates chat, evidence retrieval, risk level, and handoff output.

## Data Flow

```text
Patient Query
  -> Orchestrator
  -> SafetyAgent
  -> RAGAgent
  -> MedicationAgent
  -> CarePlanAgent
  -> HandoffAgent
  -> UI Response
```

## Why This Is Agentic

The system is not a single prompt wrapper. It routes each request through specialized agents with separate responsibilities, then combines their outputs into a final response. This makes the workflow explainable, testable, and safer for healthcare use cases.

## Production Upgrade Path

- Replace TF-IDF retrieval with FAISS, Pinecone, Weaviate, or pgvector.
- Add PDF upload and document chunking.
- Add OpenAI/Groq/Ollama generation through `healthassist/llm.py`.
- Add authentication and audit logs.
- Add clinician review queues and EHR integration.

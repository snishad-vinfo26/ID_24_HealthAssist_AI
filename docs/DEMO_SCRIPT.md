# Demo Script

## 1. Opening

"HealthAssist AI is an agentic healthcare assistant that helps patients understand health concerns, prepare for clinical visits, and identify urgent red flags. It uses RAG for grounded answers and multiple agents for safety, medication review, and clinician handoff."

## 2. Normal RAG Query

Prompt:

```text
I have increased thirst, frequent urination, and fatigue. What should I ask my doctor?
```

Show:

- Routine risk level.
- Diabetes-related retrieved evidence.
- Suggested appointment questions.
- Clinician handoff summary.

## 3. Emergency Safety Query

Prompt:

```text
My father has chest pain and sweating. What should we do?
```

Show:

- Emergency classification.
- Immediate emergency-services guidance.
- Chest-pain source.

## 4. Medication Query

Prompt:

```text
Can I take ibuprofen if I have kidney disease?
```

Show:

- Medication caution panel.
- Kidney disease warning.
- Non-prescriptive language.

## 5. Closing

"The value is reducing repetitive intake, improving patient readiness, and keeping safety guardrails visible. The technical depth is the agent orchestration plus RAG evidence retrieval, with a clear path to production vector databases and LLM APIs."

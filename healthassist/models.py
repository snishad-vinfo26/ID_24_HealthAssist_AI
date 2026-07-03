from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class KnowledgeDocument:
    id: str
    title: str
    category: str
    content: str


@dataclass(frozen=True)
class RetrievedSource:
    id: str
    title: str
    category: str
    excerpt: str
    score: float


@dataclass(frozen=True)
class UrgencyAssessment:
    level: str
    reason: str
    red_flags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AgentResult:
    answer: str
    urgency: UrgencyAssessment
    sources: list[RetrievedSource]
    medication_notes: list[str]
    clinician_handoff: str
    agent_trace: list[str]
    voice_transcript: str = ""
    image_observations: str = ""

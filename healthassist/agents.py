from __future__ import annotations

from dataclasses import dataclass

from healthassist.llm import LLMProvider
from healthassist.models import AgentResult, RetrievedSource
from healthassist.rag import LocalRAGIndex
from healthassist.safety import assess_urgency


@dataclass
class MedicationAgent:
    cautions: dict[str, list[str]]

    def check(self, question: str, patient_context: dict[str, object]) -> list[str]:
        combined = f"{question} {' '.join(str(value) for value in patient_context.values())}".lower()
        notes: list[str] = []
        for medication, cautions in self.cautions.items():
            if medication.lower() in combined:
                notes.extend([f"{medication.title()}: {item}" for item in cautions])
        return notes


@dataclass
class RAGAgent:
    rag_index: LocalRAGIndex

    def retrieve(self, question: str, patient_context: dict[str, object]) -> list[RetrievedSource]:
        context = " ".join(str(value) for value in patient_context.values() if value)
        return self.rag_index.search(f"{question} {context}", top_k=4)


@dataclass
class CarePlanAgent:
    llm_provider: LLMProvider | None = None

    def compose(
        self,
        question: str,
        patient_context: dict[str, object],
        urgency_level: str,
        sources: list[RetrievedSource],
        medication_notes: list[str],
        voice_transcript: str = "",
        image_observations: str = "",
    ) -> str:
        source_points = [source.excerpt for source in sources[:3]]

        if urgency_level == "emergency":
            lead = (
                "This may be an emergency. Please call local emergency services now or go to the nearest emergency department. "
                "Do not wait for an online answer if symptoms are happening now."
            )
        elif urgency_level == "urgent":
            lead = (
                "The symptoms you described may need prompt medical review. Consider contacting a clinician, urgent care, "
                "or a local health helpline today, especially if symptoms worsen."
            )
        else:
            lead = (
                "I can help you prepare for a healthcare conversation. This is not a diagnosis, but these points can make "
                "your next step clearer."
            )

        evidence = " ".join(source_points) if source_points else "No strong local knowledge-base match was retrieved. I should not invent a diagnosis or treatment plan from missing evidence."
        medication_text = ""
        if medication_notes:
            medication_text = "\n\nMedication cautions:\n" + "\n".join(f"- {note}" for note in medication_notes)

        context_items = [f"{key}: {value}" for key, value in patient_context.items() if value]
        context_text = "; ".join(context_items) if context_items else "No extra patient context provided."
        media_items = []
        if voice_transcript:
            media_items.append(f"Voice transcript: {voice_transcript}")
        if image_observations:
            media_items.append(f"Image observations: {image_observations}")
        media_text = "\n".join(media_items) if media_items else "No voice transcript or image observations provided."

        if self.llm_provider is not None:
            prompt = (
                f"You are a cautious healthcare assistant. Write a brief, non-diagnostic response for the user.\n"
                f"Urgency: {urgency_level}\n"
                f"Context: {context_text}\n"
                f"Media context: {media_text}\n"
                f"Known evidence: {evidence}\n"
                f"Medication notes: {medication_text or 'None'}\n"
                f"Grounding rule: Use only the provided evidence above. If the evidence is weak or missing, say that you cannot confidently answer and recommend speaking with a clinician.\n"
                f"User question: {question}"
            )
            return self.llm_provider.generate(prompt)

        return (
            f"{lead}\n\n"
            f"Based on the available context ({context_text}), useful next steps are:\n"
            f"- Track symptom start time, severity, triggers, and any changes.\n"
            f"- Bring current medications, allergies, and known conditions to the appointment.\n"
            f"- Ask what warning signs should trigger urgent or emergency care.\n"
            f"- Ask whether tests, monitoring, or follow-up are needed.\n\n"
            f"Media context: {media_text}\n\n"
            f"Relevant knowledge-base context: {evidence}"
            f"{medication_text}\n\n"
            f"If supporting evidence is missing, avoid making a diagnosis or treatment claim and recommend speaking with a clinician.\n\n"
            f"Question asked: {question}"
        )


@dataclass
class HandoffAgent:
    def summarize(
        self,
        question: str,
        patient_context: dict[str, object],
        urgency_level: str,
        medication_notes: list[str],
        voice_transcript: str = "",
        image_observations: str = "",
    ) -> str:
        context_lines = [f"- {key.replace('_', ' ').title()}: {value}" for key, value in patient_context.items() if value]
        medication_section = "\n".join(f"- {note}" for note in medication_notes) or "- No medication caution matched local data."
        media_section = "\n".join(
            item
            for item in [
                f"- Voice transcript: {voice_transcript}" if voice_transcript else "",
                f"- Image observations: {image_observations}" if image_observations else "",
            ]
            if item
        )
        return (
            f"Patient question: {question}\n"
            f"Suggested urgency: {urgency_level}\n"
            f"Provided context:\n"
            f"{chr(10).join(context_lines) if context_lines else '- Not provided'}\n"
            f"Media context:\n"
            f"{media_section or '- Not provided'}\n"
            f"Medication cautions:\n"
            f"{medication_section}\n"
            f"Suggested clinician review: confirm history, evaluate red flags, assess medications/allergies, and decide tests or follow-up."
        )


@dataclass
class HealthAssistOrchestrator:
    rag_index: LocalRAGIndex
    medication_cautions: dict[str, list[str]]
    llm_provider: LLMProvider | None = None

    def __post_init__(self) -> None:
        self.rag_agent = RAGAgent(self.rag_index)
        self.medication_agent = MedicationAgent(self.medication_cautions)
        self.care_plan_agent = CarePlanAgent(llm_provider=self.llm_provider)
        self.handoff_agent = HandoffAgent()

    def run(
        self,
        question: str,
        patient_context: dict[str, object] | None = None,
        voice_transcript: str = "",
        image_observations: str = "",
    ) -> AgentResult:
        context = patient_context or {}
        trace: list[str] = ["RouterAgent: received question and patient context"]
        media_context = {
            **context,
            "voice_transcript": voice_transcript,
            "image_observations": image_observations,
        }

        urgency = assess_urgency(question, media_context)
        trace.append(f"SafetyAgent: classified urgency as {urgency.level}")

        sources = self.rag_agent.retrieve(question, media_context)
        trace.append(f"RAGAgent: retrieved {len(sources)} evidence chunks")

        medication_notes = self.medication_agent.check(question, media_context)
        trace.append(f"MedicationAgent: found {len(medication_notes)} caution notes")

        answer = self.care_plan_agent.compose(
            question=question,
            patient_context=context,
            urgency_level=urgency.level,
            sources=sources,
            medication_notes=medication_notes,
            voice_transcript=voice_transcript,
            image_observations=image_observations,
        )
        trace.append("CarePlanAgent: composed safety-aware response")

        handoff = self.handoff_agent.summarize(
            question,
            context,
            urgency.level,
            medication_notes,
            voice_transcript=voice_transcript,
            image_observations=image_observations,
        )
        trace.append("HandoffAgent: generated clinician-ready summary")

        return AgentResult(
            answer=answer,
            urgency=urgency,
            sources=sources,
            medication_notes=medication_notes,
            clinician_handoff=handoff,
            agent_trace=trace,
            voice_transcript=voice_transcript,
            image_observations=image_observations,
        )

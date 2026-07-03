import unittest

from healthassist.agents import HealthAssistOrchestrator
from healthassist.knowledge import load_knowledge_base, load_medication_cautions
from healthassist.llm import build_llm_provider
from healthassist.rag import LocalRAGIndex


class FakeLLMProvider:
    def generate(self, prompt: str) -> str:
        return f"ollama-response:{prompt[:30]}"


def build_orchestrator() -> HealthAssistOrchestrator:
    return HealthAssistOrchestrator(
        rag_index=LocalRAGIndex.from_documents(load_knowledge_base()),
        medication_cautions=load_medication_cautions(),
    )


class HealthAssistAgentTests(unittest.TestCase):
    def test_emergency_chest_pain_detected(self):
        orchestrator = build_orchestrator()
        result = orchestrator.run("My father has chest pain and sweating", {"severity": "severe"})
        self.assertEqual(result.urgency.level, "emergency")
        self.assertIn("emergency", result.answer.lower())

    def test_diabetes_query_retrieves_sources(self):
        orchestrator = build_orchestrator()
        result = orchestrator.run("I have thirst and frequent urination", {"duration": "2 weeks"})
        self.assertTrue(result.sources)
        self.assertTrue(any("diabetes" in source.title.lower() for source in result.sources))

    def test_medication_caution_detected(self):
        orchestrator = build_orchestrator()
        result = orchestrator.run("Can I take ibuprofen?", {"known_conditions": "kidney disease"})
        self.assertTrue(result.medication_notes)
        self.assertIn("kidney", " ".join(result.medication_notes).lower())

    def test_llm_provider_can_override_answer(self):
        orchestrator = HealthAssistOrchestrator(
            rag_index=LocalRAGIndex.from_documents(load_knowledge_base()),
            medication_cautions=load_medication_cautions(),
            llm_provider=FakeLLMProvider(),
        )
        result = orchestrator.run("Headache and dizziness", {"severity": "mild"})
        self.assertTrue(result.answer.startswith("ollama-response:"))

    def test_voice_and_image_context_are_included(self):
        orchestrator = build_orchestrator()
        result = orchestrator.run(
            "I have a spreading rash",
            {"severity": "moderate"},
            voice_transcript="The rash is painful and started yesterday.",
            image_observations="Visible redness appears to be spreading.",
        )
        self.assertIn("Voice transcript", result.clinician_handoff)
        self.assertIn("Image observations", result.clinician_handoff)
        self.assertTrue(any("skin" in source.title.lower() for source in result.sources))

    def test_structured_provider_disables_external_llm(self):
        self.assertIsNone(build_llm_provider("structured"))


if __name__ == "__main__":
    unittest.main()

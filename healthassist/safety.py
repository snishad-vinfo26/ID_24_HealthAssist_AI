from __future__ import annotations

from healthassist.models import UrgencyAssessment


EMERGENCY_FLAGS = {
    "chest pain": "Chest pain can be a sign of a heart attack or other emergency.",
    "difficulty breathing": "Difficulty breathing requires immediate medical assessment.",
    "shortness of breath": "Shortness of breath may be urgent, especially if sudden or severe.",
    "stroke": "Stroke symptoms are time-sensitive.",
    "face drooping": "Face drooping can be a stroke warning sign.",
    "slurred speech": "Slurred speech can be a stroke warning sign.",
    "unconscious": "Loss of consciousness is an emergency.",
    "severe bleeding": "Severe bleeding needs emergency care.",
    "suicidal": "Suicidal thoughts require immediate crisis support.",
}

URGENT_FLAGS = {
    "high fever": "High fever may require prompt clinical review.",
    "dizziness": "Dizziness with dehydration or weakness can become serious.",
    "dehydration": "Possible dehydration should be addressed promptly.",
    "severe pain": "Severe pain needs timely evaluation.",
    "confusion": "Confusion can indicate a serious condition.",
    "pregnant": "Symptoms during pregnancy deserve cautious review.",
}


def assess_urgency(question: str, patient_context: dict[str, object] | None = None) -> UrgencyAssessment:
    text = question.lower()
    context_text = " ".join(str(value).lower() for value in (patient_context or {}).values())
    combined = f"{text} {context_text}"

    emergency_hits = [reason for phrase, reason in EMERGENCY_FLAGS.items() if phrase in combined]
    if emergency_hits:
        return UrgencyAssessment(
            level="emergency",
            reason="Emergency red-flag symptoms were detected.",
            red_flags=emergency_hits,
        )

    urgent_hits = [reason for phrase, reason in URGENT_FLAGS.items() if phrase in combined]
    if "severe" in combined:
        urgent_hits.append("The reported severity is high.")

    if urgent_hits:
        return UrgencyAssessment(
            level="urgent",
            reason="Symptoms may need prompt professional review.",
            red_flags=urgent_hits,
        )

    return UrgencyAssessment(
        level="routine",
        reason="No emergency red flags were detected from the provided information.",
        red_flags=[],
    )

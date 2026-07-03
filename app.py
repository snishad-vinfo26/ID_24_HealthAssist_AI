from __future__ import annotations

import streamlit as st
from tempfile import NamedTemporaryFile

from healthassist.agents import HealthAssistOrchestrator
from healthassist.knowledge import load_knowledge_base, load_medication_cautions
from healthassist.llm import build_llm_provider
from healthassist.multimodal import (
    analyze_image_with_groq,
    synthesize_speech_with_elevenlabs,
    synthesize_speech_with_gtts,
    transcribe_audio_with_groq,
)
from healthassist.rag import LocalRAGIndex


st.set_page_config(
    page_title="HealthAssist AI",
    page_icon="healthassist",
    layout="wide",
)


@st.cache_resource
def build_orchestrator(provider_name: str) -> HealthAssistOrchestrator:
    documents = load_knowledge_base()
    medication_cautions = load_medication_cautions()
    rag_index = LocalRAGIndex.from_documents(documents)
    return HealthAssistOrchestrator(
        rag_index=rag_index,
        medication_cautions=medication_cautions,
        llm_provider=build_llm_provider(provider_name),
    )


def _save_upload(uploaded_file) -> str:
    suffix = f".{uploaded_file.name.rsplit('.', 1)[-1]}" if "." in uploaded_file.name else ""
    with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        return temp_file.name


def risk_badge(level: str) -> str:
    colors = {
        "emergency": "#b42318",
        "urgent": "#b54708",
        "routine": "#027a48",
    }
    return colors.get(level, "#344054")


if "messages" not in st.session_state:
    st.session_state.messages = []
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "voice_transcript" not in st.session_state:
    st.session_state.voice_transcript = ""
if "image_observations" not in st.session_state:
    st.session_state.image_observations = ""

st.markdown(
    """
    <style>
    .main .block-container { padding-top: 1.5rem; max-width: 1280px; }
    .brand-title { font-size: 2rem; font-weight: 750; margin-bottom: 0.15rem; }
    .brand-subtitle { color: #475467; margin-bottom: 1.25rem; }
    .metric-card {
        border: 1px solid #d0d5dd;
        border-radius: 8px;
        padding: 0.85rem;
        background: #ffffff;
    }
    .source-card {
        border-left: 4px solid #2e90fa;
        padding: 0.75rem 1rem;
        background: #f8fbff;
        margin-bottom: 0.65rem;
    }
    .risk-pill {
        color: #ffffff;
        border-radius: 999px;
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0;
        padding: 0.25rem 0.6rem;
        text-transform: uppercase;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("HealthAssist AI")
st.write("A simple health assistant powered by AI and medical knowledge.")

provider_name = "groq"
orchestrator = build_orchestrator(provider_name)

st.subheader("Patient Context")
age = st.number_input("Age", min_value=0, max_value=120, value=34, step=1)
condition = st.text_input("Known conditions", placeholder="e.g., diabetes, asthma")
medications = st.text_input("Current medications", placeholder="e.g., metformin, ibuprofen")
duration = st.text_input("Symptom duration", placeholder="e.g., 2 days")
severity = st.selectbox("Symptom severity", ["mild", "moderate", "severe"], index=1)

st.subheader("Ask a health question")
query = st.text_area("", placeholder="I have a headache and nausea, what should I do?", height=120)

if st.button("Submit"):
    if query.strip():
        patient_context = {
            "age": age,
            "known_conditions": condition,
            "medications": medications,
            "duration": duration,
            "severity": severity,
        }
        st.session_state.latest_result = orchestrator.run(
            query,
            patient_context,
            voice_transcript=st.session_state.voice_transcript,
            image_observations=st.session_state.image_observations,
        )
    else:
        st.warning("Please enter a question before submitting.")

result = st.session_state.latest_result

if result:
    st.divider()
    st.subheader("Response")
    st.write(result.answer)

    st.markdown(f"**Urgency:** {result.urgency.level.title()} - {result.urgency.reason}")
    st.markdown(f"**Clinician handoff:** {result.clinician_handoff}")

    if result.sources:
        st.subheader("Sources")
        for source in result.sources:
            st.write(f"- {source.title}: {source.excerpt}")

    if result.agent_trace:
        st.subheader("Agent steps")
        st.write(" > ".join(result.agent_trace))
else:
    st.info("Enter a question and click Submit to see a response.")

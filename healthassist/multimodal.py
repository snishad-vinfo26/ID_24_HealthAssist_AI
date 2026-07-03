from __future__ import annotations

import base64
import os
from pathlib import Path


VISION_PROMPT = (
    "You are supporting a healthcare intake workflow. Review the uploaded image cautiously. "
    "Do not diagnose. Describe visible, medically relevant observations, uncertainty, and red flags "
    "that should prompt in-person care. Keep the response concise."
)


def encode_image(image_path: str | Path) -> str:
    return base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")


def analyze_image_with_groq(image_path: str | Path, question: str = "", model: str | None = None) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "Image received, but GROQ_API_KEY is not configured for vision analysis."

    try:
        from groq import Groq
    except ImportError:
        return "Image received, but the optional 'groq' package is not installed."

    encoded_image = encode_image(image_path)
    client = Groq(api_key=api_key)
    prompt = f"{VISION_PROMPT}\n\nPatient question: {question or 'Not provided'}"
    completion = client.chat.completions.create(
        model=model or os.getenv("GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"),
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"}},
                ],
            }
        ],
    )
    return completion.choices[0].message.content or "No image observations returned."


def transcribe_audio_with_groq(audio_path: str | Path, model: str | None = None) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "Audio received, but GROQ_API_KEY is not configured for transcription."

    try:
        from groq import Groq
    except ImportError:
        return "Audio received, but the optional 'groq' package is not installed."

    client = Groq(api_key=api_key)
    with Path(audio_path).open("rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            model=model or os.getenv("GROQ_STT_MODEL", "whisper-large-v3"),
            file=audio_file,
            language="en",
        )
    return transcription.text or ""


def synthesize_speech_with_gtts(text: str, output_path: str | Path) -> str:
    try:
        from gtts import gTTS
    except ImportError:
        return "Text-to-speech requested, but the optional 'gtts' package is not installed."

    gTTS(text=text, lang="en", slow=False).save(str(output_path))
    return str(output_path)


def synthesize_speech_with_elevenlabs(text: str, output_path: str | Path) -> str:
    api_key = os.getenv("ELEVEN_API_KEY") or os.getenv("ELEVENLABS_API_KEY")
    if not api_key:
        return "Text-to-speech requested, but ELEVEN_API_KEY is not configured."

    try:
        import elevenlabs
        from elevenlabs.client import ElevenLabs
    except ImportError:
        return "Text-to-speech requested, but the optional 'elevenlabs' package is not installed."

    client = ElevenLabs(api_key=api_key)
    audio = client.generate(
        text=text,
        voice=os.getenv("ELEVENLABS_VOICE", "Aria"),
        output_format="mp3_22050_32",
        model=os.getenv("ELEVENLABS_MODEL", "eleven_turbo_v2"),
    )
    elevenlabs.save(audio, str(output_path))
    return str(output_path)

from __future__ import annotations

import json
import os
from typing import Protocol
from urllib.error import URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class LLMProvider(Protocol):
    def generate(self, prompt: str) -> str:
        """Generate text from a prompt using an external model provider."""


class NoOpLLMProvider:
    def generate(self, prompt: str) -> str:
        raise RuntimeError("No LLM provider is configured.")


class OllamaLLMProvider:
    """Simple Ollama client for local LLM generation."""

    def __init__(self, model: str | None = None, base_url: str | None = None, timeout: int = 20) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        payload = {"model": self.model, "prompt": prompt, "stream": False}
        request = Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except (URLError, TimeoutError, OSError):
            return self._fallback_response(prompt)

        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            return self._fallback_response(prompt)

        response_text = str(data.get("response", "")).strip()
        return response_text or self._fallback_response(prompt)

    def _fallback_response(self, prompt: str) -> str:
        return f"Ollama unavailable. Please ensure Ollama is running and the model '{self.model}' is available. Prompt: {prompt[:160]}"


class GroqLLMProvider:
    """OpenAI-compatible Groq chat client using only the standard library."""

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: int = 25) -> None:
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        if not self.api_key:
            return "Groq is selected, but GROQ_API_KEY is not configured."

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a cautious, non-diagnostic healthcare assistant. Use the provided evidence and recommend professional care for red flags.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 600,
        }
        request = Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
            data = json.loads(body)
            return str(data["choices"][0]["message"]["content"]).strip()
        except (KeyError, json.JSONDecodeError, URLError, TimeoutError, OSError):
            return "Groq response unavailable. The local safety and retrieval workflow still completed."


class HuggingFaceEndpointProvider:
    """HuggingFace Inference API text-generation adapter."""

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: int = 30) -> None:
        self.model = model or os.getenv("HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
        self.api_key = api_key or os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        if not self.api_key:
            return "HuggingFace is selected, but HUGGINGFACEHUB_API_TOKEN is not configured."

        payload = {"inputs": prompt, "parameters": {"max_new_tokens": 500, "temperature": 0.2}}
        request = Request(
            f"https://api-inference.huggingface.co/models/{self.model}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
            data = json.loads(body)
            if isinstance(data, list) and data:
                generated = str(data[0].get("generated_text", "")).strip()
                return generated.removeprefix(prompt).strip() or generated
            return str(data.get("generated_text", "")).strip()
        except (AttributeError, json.JSONDecodeError, URLError, TimeoutError, OSError):
            return "HuggingFace response unavailable. The local safety and retrieval workflow still completed."


def build_llm_provider(name: str | None = None) -> LLMProvider | None:
    provider = (name or os.getenv("HEALTHASSIST_LLM_PROVIDER", "structured")).strip().lower()
    if provider in {"", "none", "local", "structured"}:
        return None
    if provider == "groq":
        return GroqLLMProvider()
    if provider in {"hf", "huggingface"}:
        return HuggingFaceEndpointProvider()
    return OllamaLLMProvider()

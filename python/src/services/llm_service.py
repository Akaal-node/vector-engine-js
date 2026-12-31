"""Local LLM answer generation service backed by Ollama (qwen3.5:2b-q4_K_M)."""

from __future__ import annotations

import logging
from typing import Any, Optional

import httpx

from src.config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)


class LLMService:
    """Calls a local Ollama server to generate grounded answers from context."""

    def __init__(
        self,
        ollama_url: str = DEFAULT_CONFIG.ollama_url,
        model: str = DEFAULT_CONFIG.llm_model,
        temperature: float = DEFAULT_CONFIG.llm_temperature,
        timeout: float = DEFAULT_CONFIG.request_timeout,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self._client = client

    def generate_answer(
        self,
        question: str,
        retrieved_documents: list[dict[str, Any]],
    ) -> str:
        """Generate an answer grounded strictly in ``retrieved_documents``."""
        if not question or not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not isinstance(retrieved_documents, list) or len(retrieved_documents) == 0:
            return "I could not find relevant information to answer your question."

        context = "\n\n".join(
            f"Document {idx + 1}:\n{(doc.get('metadata') or {}).get('text', '')}"
            for idx, doc in enumerate(retrieved_documents)
        )

        prompt = (
            "\nYou are a helpful question-answering assistant.\n\n"
            "Answer the user's question using only the information\n"
            "provided in the documents below.\n\n"
            "If the documents do not contain enough information,\n"
            "clearly say that the information is insufficient.\n\n"
            f"DOCUMENTS:\n{context}\n\n"
            f"USER QUESTION:\n{question}\n\n"
            "ANSWER:\n"
        )

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        headers = {"Content-Type": "application/json"}
        url = f"{self.ollama_url}/api/generate"

        try:
            if self._client is not None:
                response = self._client.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
            else:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(url, headers=headers, json=payload)
        except httpx.RequestError as exc:
            raise ConnectionError(
                f"Could not connect to Ollama at {self.ollama_url}. "
                f"Install and start Ollama, then run: ollama pull {self.model}"
            ) from exc

        if response.status_code == 404:
            raise RuntimeError(
                f"Ollama language model '{self.model}' was not found. "
                f"Install it with: ollama pull {self.model}"
            )

        if response.status_code != 200:
            raise RuntimeError(
                f"Ollama answer generation failed: {response.status_code}"
            )

        data = response.json()
        answer = data.get("response") if isinstance(data, dict) else None

        if not isinstance(answer, str):
            raise ValueError("Invalid response from Ollama.")

        return answer.strip()


_default_llm = LLMService()


def generate_answer(
    question: str,
    retrieved_documents: list[dict[str, Any]],
) -> str:
    """Module-level helper to generate an answer with default settings."""
    return _default_llm.generate_answer(question, retrieved_documents)

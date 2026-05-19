"""
ollama_client.py — OpenAI-compatible Ollama client
Wraps your existing Ollama endpoint. Handles the Qwen3-specific
'reasoning' field stripping to keep context window clean.
"""
import json
import httpx
from typing import Optional


OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL   = "qwen3:8b"


class OllamaClient:
    """
    Thin wrapper around Ollama's OpenAI-compatible endpoint.
    Key responsibility: strip the `reasoning` field from responses before
    they enter message history — Qwen3 reasoning tokens are expensive and
    must not be re-fed into the context window.
    """

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._client = httpx.Client(timeout=timeout)

    def chat(
        self,
        messages: list[dict],
        tools: Optional[list[dict]] = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> dict:
        """
        Send a chat completion request. Returns the full parsed response.

        Notes:
        - temperature=0.0 for deterministic tool calling (critical for agents)
        - tools=None means plain text response, no tool calling
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        response = self._client.post(
            f"{self.base_url}/chat/completions",
            json=payload,
        )
        response.raise_for_status()
        return response.json()

    def extract_message(self, response: dict) -> dict:
        """
        Extract the assistant message from a response and strip
        the `reasoning` field that Qwen3 always includes.

        WITHOUT stripping: every turn adds ~150-300 reasoning tokens
        to history that the model never needs to see again.
        This is the single biggest context bloat issue with Qwen3.
        """
        choice = response["choices"][0]
        msg = choice["message"]

        # Strip reasoning — keep only role, content, tool_calls
        clean = {"role": msg["role"]}

        content = msg.get("content") or ""
        clean["content"] = content

        tool_calls = msg.get("tool_calls")
        if tool_calls:
            clean["tool_calls"] = tool_calls

        return clean

    def finish_reason(self, response: dict) -> str:
        """
        'stop'       → model is done, no more tool calls needed
        'tool_calls' → model wants to call tools, loop should continue
        'length'     → hit max_tokens (budget guard should also catch this)
        """
        return response["choices"][0].get("finish_reason", "stop")

    def get_usage(self, response: dict) -> dict:
        """Extract usage dict for budget tracking."""
        return response.get("usage") or {}

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

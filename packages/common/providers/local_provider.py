"""
Local / Open-Weight LLM Provider.
Connects to Ollama (or any compatible local runtime) via its HTTP API.
Default model: Qwen 3 4B (qwen3:4b).

Error handling
--------------
* URLError       — Ollama not running or unreachable → ProviderError
* HTTPError 404  — model not pulled             → ProviderError with pull hint
* HTTPError 500  — Ollama internal error        → ProviderError
* JSONDecodeError — garbled response            → retry, then ProviderError
* ValidationError — schema mismatch             → retry, then ProviderError
* Empty response  — model returned blank        → retry, then ProviderError

Qwen 3 notes
------------
* think=false is sent on every request to suppress <think>…</think> reasoning
  preambles.  When format=json is used, Qwen 3 returns clean JSON directly.
* _strip_think_blocks() removes any residual thinking blocks defensively.

Never silently falls back to mock providers.
"""

import json
import logging
import re
import urllib.error
import urllib.request
from typing import Any, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from packages.common.exceptions import ProviderError
from packages.common.providers.interfaces import LLMProvider
from packages.common.config import settings

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger("amigo.providers.local")

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _strip_think_blocks(text: str) -> str:
    """Remove <think>…</think> reasoning blocks emitted by Qwen 3 in non-JSON mode."""
    return _THINK_RE.sub("", text).strip()


def _http_post(endpoint: str, payload: dict, timeout: float) -> dict:
    """Execute a single POST to an Ollama endpoint and return parsed JSON."""
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise ProviderError(
                f"Ollama model '{payload.get('model')}' not found (HTTP 404). "
                f"Run: ollama pull {payload.get('model')}"
            ) from exc
        raise ProviderError(f"Ollama HTTP error {exc.code}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise ProviderError(
            f"Ollama runtime unreachable at {endpoint}. "
            f"Is Ollama running? Start with: ollama serve"
        ) from exc


class LocalLLMProvider(LLMProvider):
    """LLM provider calling a locally-running Ollama instance."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
    ):
        self.base_url = (base_url or settings.local_base_url).rstrip("/")
        self.model_name = model_name or settings.local_model
        self.timeout = timeout if timeout is not None else settings.llm_timeout
        self.max_retries = max(1, max_retries if max_retries is not None else settings.llm_max_retries)

    # ------------------------------------------------------------------ public

    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        endpoint = f"{self.base_url}/api/generate"
        payload: dict = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": kwargs.get("temperature", 0.7)},
        }
        if system_prompt:
            payload["system"] = system_prompt
        # Qwen 3 supports think=false to suppress <think> reasoning blocks.
        # Always set it so responses are clean and predictable.
        payload["think"] = False

        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                result = _http_post(endpoint, payload, self.timeout)
                text = result.get("response", "").strip()
                if not text:
                    raise ProviderError("Ollama returned an empty text response.")
                # Strip any residual <think>…</think> blocks defensively
                text = _strip_think_blocks(text)
                if not text:
                    raise ProviderError("Response was empty after stripping think blocks.")
                return text
            except ProviderError as exc:
                last_error = exc
                logger.warning("Text generation attempt %d/%d failed: %s", attempt, self.max_retries, exc)
            except json.JSONDecodeError as exc:
                last_error = ProviderError(f"Ollama returned invalid JSON: {exc}")
                logger.warning("Text generation attempt %d/%d — JSON error: %s", attempt, self.max_retries, exc)

        raise last_error  # type: ignore[misc]

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> T:
        """
        Generate a Pydantic-validated object using Ollama's JSON format mode.
        think=false suppresses Qwen 3's reasoning preamble.
        Residual <think> blocks are stripped before JSON parsing.
        Malformed or invalid responses are retried up to max_retries times.
        """
        # Build a human-readable field description instead of the raw JSON Schema,
        # which Qwen 3 sometimes echoes back rather than populating.
        props = schema.model_json_schema().get("properties", {})
        required_fields = schema.model_json_schema().get("required", [])
        field_lines = "\n".join(
            f'  "{f}": <{props.get(f, {}).get("type", "string")}>'
            for f in required_fields
        )
        sys_prompt = (
            system_prompt
            or (
                "You are a precise academic assistant. "
                "Output ONLY a valid JSON object with these exact keys filled in. "
                "Do not output a schema. Do not use markdown. "
                "Fill every key with an actual value.\n\n"
                f"Required output format:\n{{\n{field_lines}\n}}"
            )
        )
        endpoint = f"{self.base_url}/api/generate"
        payload: dict = {
            "model": self.model_name,
            "prompt": prompt,
            "system": sys_prompt,
            "format": "json",
            "stream": False,
            "think": False,  # suppress Qwen 3 reasoning blocks
            "options": {"temperature": kwargs.get("temperature", 0.2)},
        }

        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                result = _http_post(endpoint, payload, self.timeout)
                raw = result.get("response", "").strip()
                if not raw:
                    raise ProviderError("Ollama returned an empty structured response.")
                # Strip <think>…</think> blocks (defensive — Qwen 3 with format:json
                # doesn't emit them, but guard against future model changes)
                raw = _strip_think_blocks(raw)
                # Strip markdown fences if model wrapped the JSON
                if raw.startswith("```"):
                    parts = raw.split("```")
                    raw = parts[1] if len(parts) > 1 else raw
                    if raw.startswith("json"):
                        raw = raw[4:]
                raw = raw.strip()
                if not raw:
                    raise ProviderError("Response was empty after cleaning.")
                parsed_dict = json.loads(raw)
                # Recovery: if Qwen returned a schema-wrapper object instead of an
                # instance, try to extract from known wrapper keys.
                if "properties" in parsed_dict and not any(
                    k in parsed_dict for k in schema.model_fields
                ):
                    raise ProviderError(
                        "Model returned a schema description instead of a data instance."
                    )
                return schema.model_validate(parsed_dict)
            except (ProviderError, json.JSONDecodeError) as exc:
                last_error = ProviderError(str(exc))
                logger.warning(
                    "Structured generation attempt %d/%d failed: %s", attempt, self.max_retries, exc
                )
            except ValidationError as exc:
                last_error = ProviderError(
                    f"Schema validation failed after Ollama response: {exc}"
                )
                logger.warning(
                    "Structured generation attempt %d/%d — schema mismatch: %s",
                    attempt, self.max_retries, exc,
                )

        raise ProviderError(
            f"LocalLLMProvider failed to produce valid structured output for "
            f"schema '{schema.__name__}' after {self.max_retries} attempts: {last_error}"
        )

    def is_available(self) -> bool:
        """Return True if Ollama is running and the configured model is present."""
        try:
            endpoint = f"{self.base_url}/api/tags"
            req = urllib.request.Request(endpoint)
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", [])]
            # Match on the base name without tag suffix for convenience
            base = self.model_name.split(":")[0]
            return any(base in m for m in models)
        except Exception:
            return False

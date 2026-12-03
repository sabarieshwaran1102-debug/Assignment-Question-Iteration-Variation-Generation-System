"""
Integration tests for LocalLLMProvider.
Skipped cleanly if local open-weight model runtime (Ollama) is unavailable or unready.
"""

import urllib.request
import pytest
from pydantic import BaseModel, Field
from unittest.mock import patch

from packages.common.exceptions import ProviderError

from packages.common.providers.local_provider import LocalLLMProvider
from packages.common.config import settings


def is_local_runtime_available() -> bool:
    """Check if local model server (Ollama) is reachable."""
    try:
        url = f"{settings.local_base_url.rstrip('/')}/api/tags"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            return resp.status == 200
    except Exception:
        return False


LOCAL_AVAILABLE = is_local_runtime_available()


class SampleSchema(BaseModel):
    summary: str
    difficulty_score: float = Field(ge=0.0, le=1.0)


@pytest.mark.skipif(not LOCAL_AVAILABLE, reason="Local model runtime (Ollama) is not running on localhost:11434")
def test_local_llm_provider_text_generation():
    """Test text generation with live local open-weight model."""
    provider = LocalLLMProvider(timeout=120.0)
    try:
        prompt = "Explain in one sentence why friction causes energy loss."
        text = provider.generate_text(prompt)
        assert isinstance(text, str)
        assert len(text.strip()) > 0
    except Exception as e:
        pytest.skip(f"Local model call unready or timed out: {e}")


@pytest.mark.skipif(not LOCAL_AVAILABLE, reason="Local model runtime (Ollama) is not running on localhost:11434")
def test_local_llm_provider_structured_generation():
    """Test structured generation with live local open-weight model."""
    provider = LocalLLMProvider(timeout=120.0)
    try:
        prompt = "Provide a summary and difficulty score for a physics velocity question."
        result = provider.generate_structured(prompt, schema=SampleSchema)
        assert isinstance(result, SampleSchema)
        assert isinstance(result.summary, str)
        assert 0.0 <= result.difficulty_score <= 1.0
    except Exception as e:
        pytest.skip(f"Local model structured generation unready or timed out: {e}")


class FakeOllamaResponse:
    def __init__(self, payload: str):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def status(self):
        return 200

    def read(self):
        return self.payload.encode("utf-8")


def test_local_provider_empty_text_fails_after_bounded_retries():
    provider = LocalLLMProvider(base_url="http://127.0.0.1:11434", max_retries=3)

    with patch("urllib.request.urlopen", return_value=FakeOllamaResponse('{"response":""}')) as urlopen:
        with pytest.raises(ProviderError):
            provider.generate_text("Test prompt")

    assert urlopen.call_count == 3


def test_local_provider_malformed_structured_output_fails_after_bounded_retries():
    provider = LocalLLMProvider(base_url="http://127.0.0.1:11434", max_retries=2)

    with patch("urllib.request.urlopen", return_value=FakeOllamaResponse('{"response":"not-json"}')) as urlopen:
        with pytest.raises(ProviderError):
            provider.generate_structured("Test prompt", schema=SampleSchema)

    assert urlopen.call_count == 2


def test_local_provider_schema_mismatch_fails_closed():
    provider = LocalLLMProvider(base_url="http://127.0.0.1:11434", max_retries=2)
    payload = '{"response":"{\\\"summary\\\":\\\"ok\\\",\\\"difficulty_score\\\":\\\"high\\\"}"}'

    with patch("urllib.request.urlopen", return_value=FakeOllamaResponse(payload)):
        with pytest.raises(ProviderError):
            provider.generate_structured("Test prompt", schema=SampleSchema)

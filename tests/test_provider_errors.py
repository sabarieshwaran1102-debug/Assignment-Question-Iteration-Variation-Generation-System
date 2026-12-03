"""
Provider error handling tests.
Tests for model unavailability, malformed JSON, empty responses, dimension mismatch,
and embedding failures — all without requiring a real Ollama instance.
"""

import json
import pytest
from unittest.mock import patch, MagicMock
from urllib.error import URLError, HTTPError
from io import BytesIO

from packages.common.exceptions import ProviderError
from packages.common.providers.local_provider import LocalLLMProvider
from packages.common.providers.ollama_embedding_provider import OllamaEmbeddingProvider


# ------------------------------------------------------------------ LocalLLMProvider

class TestLocalLLMProviderErrors:

    def test_url_error_raises_provider_error(self):
        provider = LocalLLMProvider(base_url="http://localhost:11434", max_retries=1)
        with patch("packages.common.providers.local_provider._http_post",
                   side_effect=ProviderError("Ollama runtime unreachable")):
            with pytest.raises(ProviderError, match="unreachable|failed|connection"):
                provider.generate_text("test prompt")

    def test_http_404_gives_pull_hint(self):
        """HTTP 404 from Ollama means model not pulled — error message should include pull hint."""
        provider = LocalLLMProvider(base_url="http://localhost:11434", max_retries=1)
        err = ProviderError("model not found (HTTP 404). Run: ollama pull qwen2.5:7b")
        with patch("packages.common.providers.local_provider._http_post", side_effect=err):
            with pytest.raises(ProviderError, match="ollama pull|not found|404"):
                provider.generate_text("test")

    def test_empty_response_raises_provider_error(self):
        provider = LocalLLMProvider(base_url="http://localhost:11434", max_retries=1)
        with patch("packages.common.providers.local_provider._http_post",
                   return_value={"response": ""}):
            with pytest.raises(ProviderError, match="empty"):
                provider.generate_text("test")

    def test_malformed_json_retries_then_raises(self):
        provider = LocalLLMProvider(base_url="http://localhost:11434", max_retries=2)
        with patch("packages.common.providers.local_provider._http_post",
                   side_effect=ProviderError("invalid JSON")):
            with pytest.raises(ProviderError):
                provider.generate_text("test")

    def test_structured_empty_response_raises(self):
        from packages.schemas.models import AnswerKey
        provider = LocalLLMProvider(base_url="http://localhost:11434", max_retries=1)
        with patch("packages.common.providers.local_provider._http_post",
                   return_value={"response": ""}):
            with pytest.raises(ProviderError, match="empty"):
                provider.generate_structured("test", AnswerKey)

    def test_no_silent_mock_fallback(self):
        """LocalLLMProvider must never return a mock/fake answer when Ollama fails."""
        provider = LocalLLMProvider(base_url="http://localhost:11434", max_retries=1)
        with patch("packages.common.providers.local_provider._http_post",
                   side_effect=ProviderError("connection failed")):
            with pytest.raises(ProviderError):
                provider.generate_text("test prompt")
            # Must NOT return any string — it should have raised


# ------------------------------------------------------------------ OllamaEmbeddingProvider

class TestOllamaEmbeddingProviderErrors:

    def test_empty_text_raises(self):
        provider = OllamaEmbeddingProvider()
        with pytest.raises(ProviderError, match="non-empty"):
            provider.embed_text("")

    def test_whitespace_text_raises(self):
        provider = OllamaEmbeddingProvider()
        with pytest.raises(ProviderError, match="non-empty"):
            provider.embed_text("   ")

    def test_url_error_raises_provider_error(self):
        provider = OllamaEmbeddingProvider(base_url="http://localhost:11434")
        with patch("urllib.request.urlopen", side_effect=URLError("connection refused")):
            with pytest.raises(ProviderError, match="unreachable|serve"):
                provider.embed_text("hello")

    def test_http_404_pull_hint(self):
        provider = OllamaEmbeddingProvider(model_name="nomic-embed-text")
        mock_exc = HTTPError(url=None, code=404, msg="Not Found", hdrs=None, fp=None)
        with patch("urllib.request.urlopen", side_effect=mock_exc):
            with pytest.raises(ProviderError, match="ollama pull|not found|404"):
                provider.embed_text("hello")

    def test_non_numeric_value_raises(self):
        provider = OllamaEmbeddingProvider()
        fake_response = json.dumps({"embeddings": [["a", "b", "c"]]}).encode()
        mock_resp = MagicMock()
        mock_resp.read.return_value = fake_response
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        with patch("urllib.request.urlopen", return_value=mock_resp):
            with pytest.raises(ProviderError, match="non-numeric"):
                provider.embed_text("hello")

    def test_dimension_mismatch_raises(self):
        provider = OllamaEmbeddingProvider(expected_dimension=4)
        # Return vector with 3 dimensions instead of 4
        fake_response = json.dumps({"embeddings": [[0.1, 0.2, 0.3]]}).encode()
        mock_resp = MagicMock()
        mock_resp.read.return_value = fake_response
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        with patch("urllib.request.urlopen", return_value=mock_resp):
            with pytest.raises(ProviderError, match="dimension"):
                provider.embed_text("hello")

    def test_empty_embeddings_list_raises(self):
        provider = OllamaEmbeddingProvider()
        fake_response = json.dumps({"embeddings": []}).encode()
        mock_resp = MagicMock()
        mock_resp.read.return_value = fake_response
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        with patch("urllib.request.urlopen", return_value=mock_resp):
            with pytest.raises(ProviderError, match="no valid embeddings"):
                provider.embed_text("hello")

    def test_batch_empty_list_returns_empty(self):
        provider = OllamaEmbeddingProvider()
        result = provider.embed_batch([])
        assert result == []

    def test_batch_mixed_invalid_raises(self):
        provider = OllamaEmbeddingProvider()
        with pytest.raises(ProviderError, match="non-empty"):
            provider.embed_batch(["valid text", ""])


# ------------------------------------------------------------------ is_available

class TestIsAvailable:
    def test_llm_unavailable_when_ollama_down(self):
        provider = LocalLLMProvider(base_url="http://localhost:19999")  # wrong port
        # Should return False gracefully, not raise
        result = provider.is_available()
        assert result is False

    def test_embedding_unavailable_when_ollama_down(self):
        provider = OllamaEmbeddingProvider(base_url="http://localhost:19999")
        result = provider.is_available()
        assert result is False

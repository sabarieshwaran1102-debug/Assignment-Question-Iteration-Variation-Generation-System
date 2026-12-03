"""
Tests proving that when LLM_PROVIDER=local is configured the dependency injection
factories return LocalLLMProvider / OllamaEmbeddingProvider, never Mock variants.

These tests do NOT make network calls.  They patch the settings singleton directly
so the factory functions read the patched values regardless of import-time caching.
"""

import pytest
from unittest.mock import patch

from packages.common.providers.mock_provider import MockLLMProvider, MockEmbeddingProvider
from packages.common.providers.local_provider import LocalLLMProvider
from packages.common.providers.ollama_embedding_provider import OllamaEmbeddingProvider
from packages.common.exceptions import ProviderError
import packages.common.config as _cfg_module
import apps.api.dependencies as _deps_module


def _make_settings(**overrides):
    """Return a Settings-like object with the given field overrides."""
    import packages.common.config as cfg
    # Build a fresh Settings by overriding the singleton's fields
    base = {
        "llm_provider":        "mock",
        "local_model":         "qwen3:4b",
        "local_base_url":      "http://localhost:11434",
        "llm_timeout":         90.0,
        "llm_max_retries":     3,
        "embedding_provider":  "mock",
        "embedding_model":     "nomic-embed-text:latest",
        "embedding_dimension": 768,
        "embedding_timeout":   60.0,
        "duplicate_threshold": 0.85,
        "equivalence_tolerance": 0.25,
        "max_regeneration_attempts": 12,
        "log_level":           "INFO",
        "db_path":             "data/amigo.db",
    }
    base.update(overrides)
    return cfg.Settings(**base)


def _llm_factory(settings_obj):
    """Replicate get_llm_provider() logic against an explicit settings object."""
    name = settings_obj.llm_provider.lower()
    if name in {"local", "ollama"}:
        return LocalLLMProvider(
            base_url=settings_obj.local_base_url,
            model_name=settings_obj.local_model,
            timeout=settings_obj.llm_timeout,
            max_retries=settings_obj.llm_max_retries,
        )
    if name == "mock":
        return MockLLMProvider()
    raise ProviderError(f"Unsupported LLM provider: {settings_obj.llm_provider!r}")


def _emb_factory(settings_obj):
    """Replicate get_embedding_provider() logic against an explicit settings object."""
    name = settings_obj.embedding_provider.lower()
    if name in {"ollama", "local"}:
        return OllamaEmbeddingProvider(
            base_url=settings_obj.local_base_url,
            model_name=settings_obj.embedding_model,
            expected_dimension=settings_obj.embedding_dimension,
            timeout=settings_obj.embedding_timeout,
        )
    if name == "mock":
        if settings_obj.llm_provider.lower() in {"local", "ollama"}:
            raise ProviderError(
                "Mock embeddings cannot be used with local/ollama generation. "
                "Set EMBEDDING_PROVIDER=ollama."
            )
        return MockEmbeddingProvider(dimension=64)
    raise ProviderError(f"Unsupported embedding provider: {settings_obj.embedding_provider!r}")


# ------------------------------------------------------------------ LLM factory

class TestLLMProviderSelection:

    def test_mock_mode_returns_mock_llm(self):
        s = _make_settings(llm_provider="mock")
        p = _llm_factory(s)
        assert isinstance(p, MockLLMProvider), f"Expected MockLLMProvider, got {type(p).__name__}"

    def test_local_mode_returns_local_llm(self):
        s = _make_settings(llm_provider="local")
        p = _llm_factory(s)
        assert isinstance(p, LocalLLMProvider), f"Expected LocalLLMProvider, got {type(p).__name__}"

    def test_ollama_mode_returns_local_llm(self):
        s = _make_settings(llm_provider="ollama")
        p = _llm_factory(s)
        assert isinstance(p, LocalLLMProvider)

    def test_local_mode_never_returns_mock(self):
        s = _make_settings(llm_provider="local")
        p = _llm_factory(s)
        assert not isinstance(p, MockLLMProvider), "LOCAL mode must NOT return MockLLMProvider"

    def test_local_mode_model_name_is_qwen3(self):
        s = _make_settings(llm_provider="local", local_model="qwen3:4b")
        p = _llm_factory(s)
        assert isinstance(p, LocalLLMProvider)
        assert p.model_name == "qwen3:4b", f"Expected qwen3:4b, got {p.model_name}"

    def test_local_mode_base_url_configured(self):
        s = _make_settings(llm_provider="local", local_base_url="http://localhost:11434")
        p = _llm_factory(s)
        assert isinstance(p, LocalLLMProvider)
        assert "11434" in p.base_url

    def test_unsupported_provider_raises(self):
        s = _make_settings(llm_provider="openai")
        with pytest.raises(ProviderError):
            _llm_factory(s)

    def test_unsupported_provider_raises_not_returns_mock(self):
        s = _make_settings(llm_provider="cloud_llm")
        try:
            result = _llm_factory(s)
            pytest.fail(f"Should have raised ProviderError, got {type(result).__name__}")
        except ProviderError:
            pass  # expected


# ------------------------------------------------------------------ Embedding factory

class TestEmbeddingProviderSelection:

    def test_mock_mode_returns_mock_embedding(self):
        s = _make_settings(llm_provider="mock", embedding_provider="mock")
        p = _emb_factory(s)
        assert isinstance(p, MockEmbeddingProvider)

    def test_ollama_mode_returns_ollama_embedding(self):
        s = _make_settings(llm_provider="mock", embedding_provider="ollama")
        p = _emb_factory(s)
        assert isinstance(p, OllamaEmbeddingProvider)

    def test_local_mode_returns_ollama_embedding(self):
        s = _make_settings(llm_provider="mock", embedding_provider="local")
        p = _emb_factory(s)
        assert isinstance(p, OllamaEmbeddingProvider)

    def test_ollama_mode_never_returns_mock(self):
        s = _make_settings(llm_provider="mock", embedding_provider="ollama")
        p = _emb_factory(s)
        assert not isinstance(p, MockEmbeddingProvider)

    def test_ollama_embedding_model_name(self):
        s = _make_settings(
            llm_provider="mock",
            embedding_provider="ollama",
            embedding_model="nomic-embed-text:latest",
        )
        p = _emb_factory(s)
        assert isinstance(p, OllamaEmbeddingProvider)
        assert "nomic" in p.model_name

    def test_ollama_embedding_dimension(self):
        s = _make_settings(
            llm_provider="mock",
            embedding_provider="ollama",
            embedding_dimension=768,
        )
        p = _emb_factory(s)
        assert isinstance(p, OllamaEmbeddingProvider)
        assert p.expected_dimension == 768

    def test_mock_embedding_with_local_llm_raises(self):
        """Mock embeddings must be rejected when LLM is real."""
        s = _make_settings(llm_provider="local", embedding_provider="mock")
        with pytest.raises(ProviderError, match="Mock embeddings cannot"):
            _emb_factory(s)

    def test_unsupported_embedding_provider_raises(self):
        s = _make_settings(embedding_provider="pinecone")
        with pytest.raises(ProviderError):
            _emb_factory(s)


# ------------------------------------------------------------------ Settings defaults

class TestSettingsDefaults:

    def test_config_model_default_is_qwen3(self):
        """config.py must default LOCAL_MODEL to qwen3:4b (the installed model)."""
        import os, importlib
        # Read default without any env override
        saved = os.environ.pop("LOCAL_MODEL", None)
        try:
            import packages.common.config as cfg
            s = cfg.Settings()
            assert s.local_model == "qwen3:4b", (
                f"Default LOCAL_MODEL should be qwen3:4b, got {s.local_model}"
            )
        finally:
            if saved is not None:
                os.environ["LOCAL_MODEL"] = saved

    def test_config_embedding_model_default_is_nomic_latest(self):
        import os
        saved = os.environ.pop("EMBEDDING_MODEL", None)
        try:
            import packages.common.config as cfg
            s = cfg.Settings()
            assert s.embedding_model == "nomic-embed-text:latest", (
                f"Default EMBEDDING_MODEL should be nomic-embed-text:latest, got {s.embedding_model}"
            )
        finally:
            if saved is not None:
                os.environ["EMBEDDING_MODEL"] = saved

    def test_config_embedding_dimension_default_is_768(self):
        import packages.common.config as cfg
        s = cfg.Settings()
        assert s.embedding_dimension == 768

    def test_settings_object_accepts_local_values(self):
        s = _make_settings(llm_provider="local", local_model="qwen3:4b")
        assert s.llm_provider == "local"
        assert s.local_model == "qwen3:4b"

    def test_settings_object_accepts_ollama_embedding(self):
        s = _make_settings(embedding_provider="ollama", embedding_model="nomic-embed-text:latest")
        assert s.embedding_provider == "ollama"
        assert s.embedding_model == "nomic-embed-text:latest"


# ------------------------------------------------------------------ Think-block stripping

class TestThinkBlockStripping:

    def test_strips_think_block(self):
        from packages.common.providers.local_provider import _strip_think_blocks
        raw = "<think>Some long reasoning here...</think>\n20 m/s"
        assert _strip_think_blocks(raw) == "20 m/s"

    def test_strips_multiple_think_blocks(self):
        from packages.common.providers.local_provider import _strip_think_blocks
        raw = "<think>block1</think> answer <think>block2</think> end"
        result = _strip_think_blocks(raw)
        assert "<think>" not in result
        assert "answer" in result

    def test_no_think_block_unchanged(self):
        from packages.common.providers.local_provider import _strip_think_blocks
        raw = "20 m/s\nExplanation: v = d/t"
        assert _strip_think_blocks(raw) == raw

    def test_strips_multiline_think_block(self):
        from packages.common.providers.local_provider import _strip_think_blocks
        raw = "<think>\nline1\nline2\n</think>\n{\"answer\": \"20 m/s\"}"
        result = _strip_think_blocks(raw)
        assert "<think>" not in result
        assert '{"answer": "20 m/s"}' in result

    def test_case_insensitive_stripping(self):
        from packages.common.providers.local_provider import _strip_think_blocks
        raw = "<THINK>reasoning</THINK>answer"
        result = _strip_think_blocks(raw)
        assert "answer" in result
        assert "<THINK>" not in result.upper() or "THINK" not in result.upper()

    def test_empty_string_unchanged(self):
        from packages.common.providers.local_provider import _strip_think_blocks
        assert _strip_think_blocks("") == ""


# ------------------------------------------------------------------ Dependencies wiring

class TestDependenciesWiring:
    """Verify get_llm_provider / get_embedding_provider in dependencies.py
    return the right class when settings is patched."""

    def test_get_llm_local_returns_local_provider(self):
        s = _make_settings(
            llm_provider="local",
            local_model="qwen3:4b",
            local_base_url="http://localhost:11434",
            llm_timeout=90.0,
            llm_max_retries=3,
        )
        with patch.object(_cfg_module, "settings", s):
            # Also patch the settings inside deps module
            with patch.object(_deps_module, "settings", s, create=True):
                from apps.api.dependencies import get_llm_provider
                p = get_llm_provider()
        assert isinstance(p, LocalLLMProvider), f"Expected LocalLLMProvider, got {type(p).__name__}"
        assert not isinstance(p, MockLLMProvider)

    def test_get_llm_mock_returns_mock_provider(self):
        s = _make_settings(llm_provider="mock")
        with patch.object(_cfg_module, "settings", s):
            with patch.object(_deps_module, "settings", s, create=True):
                from apps.api.dependencies import get_llm_provider
                p = get_llm_provider()
        assert isinstance(p, MockLLMProvider)

    def test_get_embedding_ollama_returns_ollama_provider(self):
        s = _make_settings(
            llm_provider="mock",
            embedding_provider="ollama",
            embedding_model="nomic-embed-text:latest",
            embedding_dimension=768,
        )
        with patch.object(_cfg_module, "settings", s):
            with patch.object(_deps_module, "settings", s, create=True):
                from apps.api.dependencies import get_embedding_provider
                p = get_embedding_provider()
        assert isinstance(p, OllamaEmbeddingProvider)
        assert not isinstance(p, MockEmbeddingProvider)

    def test_get_embedding_mock_with_local_llm_raises(self):
        s = _make_settings(llm_provider="local", embedding_provider="mock")
        with patch.object(_cfg_module, "settings", s):
            with patch.object(_deps_module, "settings", s, create=True):
                from apps.api.dependencies import get_embedding_provider
                with pytest.raises(ProviderError, match="Mock embeddings cannot"):
                    get_embedding_provider()

    def test_get_llm_local_model_is_qwen3(self):
        s = _make_settings(llm_provider="local", local_model="qwen3:4b")
        with patch.object(_cfg_module, "settings", s):
            with patch.object(_deps_module, "settings", s, create=True):
                from apps.api.dependencies import get_llm_provider
                p = get_llm_provider()
        assert isinstance(p, LocalLLMProvider)
        assert p.model_name == "qwen3:4b"

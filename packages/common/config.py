"""
Configuration settings for AMIGO backend.
Reads from environment variables; all values have safe defaults for mock/dev mode.
"""

import os
from pydantic import BaseModel


class Settings(BaseModel):
    """Application configuration settings."""

    # ------------------------------------------------------------------ LLM
    llm_provider: str = os.getenv("LLM_PROVIDER", "mock")
    local_model: str = os.getenv("LOCAL_MODEL", "qwen3:4b")
    local_base_url: str = os.getenv("LOCAL_BASE_URL", "http://localhost:11434")
    llm_timeout: float = float(os.getenv("LLM_TIMEOUT", "180.0"))
    llm_max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "3"))

    # ------------------------------------------------------------ Embeddings
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "mock")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest")
    embedding_dimension: int = int(os.getenv("EMBEDDING_DIMENSION", "768"))
    embedding_timeout: float = float(os.getenv("EMBEDDING_TIMEOUT", "60.0"))

    # -------------------------------------------------------- Quality gates
    duplicate_threshold: float = float(os.getenv("DUPLICATE_THRESHOLD", "0.85"))
    equivalence_tolerance: float = float(os.getenv("EQUIVALENCE_TOLERANCE", "0.25"))
    max_regeneration_attempts: int = int(os.getenv("MAX_REGENERATION_ATTEMPTS", "12"))

    # ------------------------------------------------------------ Misc
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    db_path: str = os.getenv("DB_PATH", "data/amigo.db")


settings = Settings()

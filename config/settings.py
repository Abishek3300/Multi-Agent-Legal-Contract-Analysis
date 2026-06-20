"""
Central configuration for the whole project.
Reads from config/.env — copy config/.env.example to config/.env and fill in real values.
"""
import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel

ENV_PATH = Path(__file__).parent / ".env"
load_dotenv(ENV_PATH)


class Settings(BaseModel):
    # Gemini
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model_id: str = os.getenv("GEMINI_MODEL_ID", "gemini-2.5-flash")

    # Custom LLM Settings (OpenAI / OpenRouter / DeepSeek)
    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model_id: str = os.getenv("LLM_MODEL_ID", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "")

    # Postgres
    postgres_host: str = os.getenv("POSTGRES_HOST", "localhost")
    postgres_port: int = int(os.getenv("POSTGRES_PORT", "5432"))
    postgres_db: str = os.getenv("POSTGRES_DB", "legal_rag")
    postgres_user: str = os.getenv("POSTGRES_USER", "legal_rag")
    postgres_password: str = os.getenv("POSTGRES_PASSWORD", "")

    # Qdrant
    qdrant_host: str = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port: int = int(os.getenv("QDRANT_PORT", "6333"))
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "contract_chunks")

    # Chunking
    parent_chunk_min_tokens: int = int(os.getenv("PARENT_CHUNK_MIN_TOKENS", "800"))
    parent_chunk_max_tokens: int = int(os.getenv("PARENT_CHUNK_MAX_TOKENS", "1200"))
    child_chunk_min_tokens: int = int(os.getenv("CHILD_CHUNK_MIN_TOKENS", "250"))
    child_chunk_max_tokens: int = int(os.getenv("CHILD_CHUNK_MAX_TOKENS", "350"))

    # Agent thresholds
    absence_similarity_threshold: float = float(os.getenv("ABSENCE_SIMILARITY_THRESHOLD", "0.65"))

    # Concurrency
    max_concurrent_llm_calls: int = int(os.getenv("MAX_CONCURRENT_LLM_CALLS", "8"))

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()


def validate_settings() -> None:
    """Call this at startup to fail fast with a clear message instead of a deep stack trace."""
    provider = settings.llm_provider.lower()
    if provider == "gemini":
        if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is not set. Please copy config/.env.example to config/.env "
                "and set a valid GEMINI_API_KEY."
            )
    else:
        key = settings.llm_api_key or settings.gemini_api_key
        if not key or key in ("your_api_key_here", "your_gemini_api_key_here", ""):
            raise ValueError(
                f"API Key is not configured for provider '{provider}'. Please set LLM_API_KEY in config/.env."
            )
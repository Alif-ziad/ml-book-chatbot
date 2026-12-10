"""Settings, read from environment variables (and a local .env file if present)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    book_path: Path = Path(os.getenv("BOOK_PATH", ROOT / "data" / "Machine_Learning_Essentials.pdf"))
    processed_dir: Path = ROOT / "data" / "processed"
    figures_dir: Path = ROOT / "data" / "processed" / "figures"
    figure_descriptions: Path = ROOT / "data" / "figure_descriptions.json"

    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    model_cache: Path = Path(os.getenv("MODEL_CACHE", ROOT / ".cache" / "fastembed"))
    top_k: int = int(os.getenv("TOP_K", "6"))
    # below this cosine similarity no excerpt is about the question, so we answer "I don't know"
    # without calling the model (e.g. "What is the capital of France?" scores about 0.39)
    min_similarity: float = float(os.getenv("MIN_SIMILARITY", "0.45"))

    llm_provider: str = os.getenv("LLM_PROVIDER", "groq").lower()      # groq | gemini
    groq_api_key: str = field(default=os.getenv("GROQ_API_KEY", ""), repr=False)  # never printed
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    gemini_api_key: str = field(default=os.getenv("GEMINI_API_KEY", ""), repr=False)  # never printed
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    llm_timeout: float = float(os.getenv("LLM_TIMEOUT", "60"))

    max_question_chars: int = 1000


settings = Settings()

from __future__ import annotations

import argparse
import os
from pathlib import Path


DEFAULT_BASE_URL = "https://support.optisigns.com"
DEFAULT_LOCALE = "en-us"
DEFAULT_MIN_ARTICLES = 30
DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"
DEFAULT_GENERATION_MODEL = "models/gemini-2.5-flash"

SYSTEM_PROMPT = (
    "You are OptiBot, the customer-support bot for OptiSigns.com.\n"
    "\u2022 Tone: helpful, factual, concise.\n"
    "\u2022 Only answer using the uploaded docs.\n"
    "\u2022 Max 5 bullet points; else link to the doc.\n"
    '\u2022 Cite up to 3 "Article URL:" lines per reply.'
)


def normalize_embedding_model(model: str | None) -> str:
    if not model or model == "models/text-embedding-004":
        return DEFAULT_EMBEDDING_MODEL
    return model


def normalize_generation_model(model: str | None) -> str:
    if not model or model in {"gemini-pro", "gemini-1.5-flash", "models/gemini-1.5-flash"}:
        return DEFAULT_GENERATION_MODEL
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape OptiSigns support docs and sync them to Chroma + Gemini.")
    parser.add_argument("--base-url", default=os.getenv("SOURCE_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--locale", default=os.getenv("SOURCE_LOCALE", DEFAULT_LOCALE))
    parser.add_argument("--max-articles", type=int, default=int(os.getenv("MAX_ARTICLES", str(DEFAULT_MIN_ARTICLES))))
    parser.add_argument("--data-dir", type=Path, default=Path(os.getenv("DATA_DIR", "data")))
    parser.add_argument("--logs-dir", type=Path, default=Path(os.getenv("LOGS_DIR", "logs")))
    parser.add_argument("--skip-upload", action="store_true", default=os.getenv("SKIP_UPLOAD", "").lower() == "true")
    parser.add_argument("--chroma-db-dir", default=os.getenv("CHROMA_DB_DIR", "data/chroma_db"))
    parser.add_argument("--force-reindex", action="store_true", default=os.getenv("FORCE_REINDEX", "").lower() == "true")
    parser.add_argument("--embedding-model", default=normalize_embedding_model(os.getenv("GEMINI_EMBEDDING_MODEL")))
    parser.add_argument("--generation-model", default=normalize_generation_model(os.getenv("GEMINI_GENERATION_MODEL")))
    parser.add_argument("--chunk-size-chars", type=int, default=int(os.getenv("CHUNK_SIZE_CHARS", "6000")))
    parser.add_argument("--chunk-overlap-chars", type=int, default=int(os.getenv("CHUNK_OVERLAP_CHARS", "600")))
    parser.add_argument("--embedding-sleep-seconds", type=float, default=float(os.getenv("EMBEDDING_SLEEP_SECONDS", "2")))
    return parser.parse_args()

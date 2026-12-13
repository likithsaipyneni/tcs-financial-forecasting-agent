"""Embedding model factory supporting Gemini API and local HuggingFace models."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

_embeddings_cache: dict[tuple[str, str], Embeddings] = {}


def get_embeddings(settings: Settings) -> Embeddings:
    """
    Return a cached Embeddings instance based on `settings.embedding_provider`.

    Supported providers:
      - "gemini": GoogleGenerativeAIEmbeddings via GEMINI_API_KEY
      - "huggingface": local sentence-transformers model via HuggingFaceEmbeddings
    """
    provider = (settings.embedding_provider or "huggingface").strip().lower()

    if provider == "gemini":
        model_name = settings.gemini_embedding_model
        cache_key = ("gemini", model_name)
        if cache_key not in _embeddings_cache:
            if not settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini")
            try:
                from langchain_google_genai import GoogleGenerativeAIEmbeddings

                logger.info("Using Gemini embedding model: %s", model_name)
                _embeddings_cache[cache_key] = GoogleGenerativeAIEmbeddings(
                    model=model_name,
                    google_api_key=settings.gemini_api_key,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to initialize Gemini embeddings '{model_name}': {exc}"
                ) from exc
        return _embeddings_cache[cache_key]

    model_name = settings.embedding_model
    cache_key = ("huggingface", model_name)
    if cache_key not in _embeddings_cache:
        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings

            logger.info("Loading HuggingFace embedding model: %s", model_name)
            _embeddings_cache[cache_key] = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model '{model_name}': {exc}"
            ) from exc

    return _embeddings_cache[cache_key]

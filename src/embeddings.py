"""
embeddings.py
-------------
Responsible for converting text into high-dimensional vector representations
using Google's official Gemini API (gemini-embedding-001 / text-embedding-004).

Why Embeddings?
---------------
Computers cannot directly understand the semantic meaning of sentences through plain text.
An embedding model converts text into a dense vector (a list of numbers)
where text with similar meaning has vectors that are geometrically close to each other.
"""

import os
from typing import List, Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class GeminiEmbeddingService:
    """
    Service wrapper around Google Gemini's embedding models.
    Supports current Gemini models (gemini-embedding-001, gemini-embedding-2, text-embedding-004).
    """

    DEFAULT_MODEL = "gemini-embedding-001"
    FALLBACK_MODELS = ["gemini-embedding-001", "gemini-embedding-2", "text-embedding-004"]

    def __init__(self, api_key: Optional[str] = None, model: str = DEFAULT_MODEL):
        """
        Initializes the embedding service.

        Args:
            api_key: Optional API key. If not provided, reads from GEMINI_API_KEY environment variable.
            model: Name of the Gemini embedding model (default: 'gemini-embedding-001').
        """
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model
        self._client = None

        self._validate_api_key()

    def _validate_api_key(self) -> None:
        """Validates that a valid API key is present."""
        if not self.api_key or self.api_key.strip() in ("", "your_api_key_here"):
            raise ValueError(
                "Gemini API key is missing or set to placeholder.\n"
                "Please configure 'GEMINI_API_KEY' in your .env file.\n"
                "You can get an API key from Google AI Studio: https://aistudio.google.com/"
            )

    @property
    def client(self):
        """Lazy-initializes and returns the official Google GenAI client."""
        if self._client is None:
            try:
                from google import genai

                self._client = genai.Client(api_key=self.api_key)
            except ImportError as e:
                raise ImportError(
                    "The 'google-genai' library is required. Install it using 'pip install google-genai'."
                ) from e
            except Exception as e:
                raise RuntimeError(f"Failed to initialize Gemini Client: {e}") from e
        return self._client

    def _call_embed_api(self, contents):
        """Attempts embedding call with the current model and graceful fallbacks."""
        models_to_try = [self.model] + [m for m in self.FALLBACK_MODELS if m != self.model]
        last_error = None

        for model_candidate in models_to_try:
            try:
                response = self.client.models.embed_content(
                    model=model_candidate,
                    contents=contents,
                )
                if response and response.embeddings:
                    # Update active model on success
                    self.model = model_candidate
                    return response
            except Exception as e:
                last_error = e
                # Try next model candidate
                continue

        raise RuntimeError(f"All embedding models failed: {last_error}")

    def embed_text(self, text: str) -> List[float]:
        """
        Generates an embedding vector for a single string (such as a user question).

        Args:
            text: Input text string.

        Returns:
            List[float]: High-dimensional vector representation.
        """
        text = text.strip()
        if not text:
            raise ValueError("Cannot generate embedding for empty text.")

        response = self._call_embed_api(text)
        if not response.embeddings or not response.embeddings[0].values:
            raise RuntimeError("Gemini API returned an empty embedding response.")

        return list(response.embeddings[0].values)

    def embed_texts(self, texts: List[str], batch_size: int = 16) -> List[List[float]]:
        """
        Generates embeddings for a list of document chunks, batching them
        to respect API payload sizes.

        Args:
            texts: List of text strings to embed.
            batch_size: Number of texts per batch request (default 16).

        Returns:
            List[List[float]]: List of embedding vectors corresponding to the input texts.
        """
        if not texts:
            return []

        all_embeddings: List[List[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self._call_embed_api(batch)
            if not response.embeddings:
                raise RuntimeError(f"Gemini API returned empty embeddings for batch {i // batch_size + 1}.")

            for emb in response.embeddings:
                all_embeddings.append(list(emb.values))

        return all_embeddings

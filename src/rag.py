"""
rag.py
------
Orchestrates the entire Retrieval-Augmented Generation (RAG) pipeline:
1. Ingestion: Reads document, splits into chunks, computes embeddings, and indexes in ChromaDB.
2. Querying: Embeds user question, retrieves top-k relevant chunks from ChromaDB.
3. Grounding & Generation: Assembles retrieved context and question into a strict grounded prompt
   and calls Gemini LLM to produce a factual, grounded response.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dotenv import load_dotenv

from document_loader import load_document
from chunker import chunk_text
from embeddings import GeminiEmbeddingService
from vector_store import ChromaVectorStore

# Load environment variables
load_dotenv()


class SimpleRAG:
    """
    Beginner-friendly RAG orchestrator connecting document ingestion,
    ChromaDB retrieval, and Gemini LLM answer generation.
    """

    DEFAULT_GENERATION_MODEL = "gemini-3.5-flash-lite"

    def __init__(
        self,
        api_key: Optional[str] = None,
        persist_directory: str = "data/chroma",
        collection_name: str = "rag_knowledge_base",
        generation_model: str = DEFAULT_GENERATION_MODEL,
    ):
        """
        Initializes the RAG system components.

        Args:
            api_key: Optional Gemini API key. Defaults to GEMINI_API_KEY environment variable.
            persist_directory: Folder path where ChromaDB persists data.
            collection_name: Name of the vector collection.
            generation_model: Gemini model identifier for text generation (e.g. 'gemini-2.5-flash').
        """
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.generation_model = generation_model

        # Initialize ChromaDB vector store
        self.vector_store = ChromaVectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )

        # Embedding service (initialized lazily or immediately)
        self._embedding_service: Optional[GeminiEmbeddingService] = None

    @property
    def embedding_service(self) -> GeminiEmbeddingService:
        """Returns or initializes the embedding service."""
        if self._embedding_service is None:
            self._embedding_service = GeminiEmbeddingService(api_key=self.api_key)
        return self._embedding_service

    def index_document(
        self,
        file_path: str,
        chunk_size: int = 600,
        chunk_overlap: int = 80,
        force_reindex: bool = False,
    ) -> Tuple[int, bool]:
        """
        Loads, chunks, embeds, and stores a document in the vector database.

        Args:
            file_path: Path to the .txt document.
            chunk_size: Size of character chunks (default 600).
            chunk_overlap: Overlap between adjacent chunks (default 80).
            force_reindex: If True, re-indexes even if chunks already exist.

        Returns:
            Tuple[int, bool]: (number_of_chunks, was_reindexed)
        """
        path = Path(file_path)
        source_name = path.name

        # Check if already indexed to prevent unnecessary API embedding costs
        if not force_reindex and self.vector_store.contains_document(source_name):
            return self.vector_store.count(), False

        # 1. Load document
        clean_text = load_document(file_path)

        # 2. Chunk text
        chunks = chunk_text(
            text=clean_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            source_name=source_name,
        )

        if not chunks:
            raise ValueError(f"No chunks could be extracted from '{source_name}'.")

        # 3. Generate embeddings
        chunk_texts = [c["text"] for c in chunks]
        embeddings = self.embedding_service.embed_texts(chunk_texts)

        # 4. Store in ChromaDB
        indexed_count = self.vector_store.add_chunks(chunks=chunks, embeddings=embeddings)

        return indexed_count, True

    def retrieve(self, question: str, top_k: int = 3) -> List[Dict]:
        """
        Retrieves the top-k most relevant chunks for a user question.

        Args:
            question: The user's input question string.
            top_k: Number of chunks to retrieve (default: 3).

        Returns:
            List[Dict]: List of retrieved chunk dictionaries with relevance info.
        """
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")

        if self.vector_store.is_empty():
            raise RuntimeError(
                "No documents have been indexed yet. Please index a document before asking questions."
            )

        # Generate embedding for the question
        query_embedding = self.embedding_service.embed_text(question)

        # Search ChromaDB
        return self.vector_store.search(query_embedding=query_embedding, top_k=top_k)

    def build_grounded_prompt(self, question: str, context_chunks: List[Dict]) -> str:
        """
        Constructs the grounded prompt sent to Gemini LLM.

        Args:
            question: User question.
            context_chunks: List of retrieved context chunks.

        Returns:
            str: Formatted grounded prompt.
        """
        # Format context chunks clearly
        formatted_context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            formatted_context_parts.append(f"[Excerpt {i}]:\n{chunk['text']}")

        joined_context = "\n\n".join(formatted_context_parts)

        prompt = f"""CONTEXT:
{joined_context}

QUESTION:
{question}

INSTRUCTIONS:
Answer using the provided context.
If the answer cannot be found in the provided context, clearly say that the information was not found in the document.
Do not intentionally fabricate information.
"""
        return prompt

    def generate_answer(self, prompt: str) -> str:
        """
        Sends the grounded prompt to Google Gemini LLM and returns the generated answer.

        Args:
            prompt: The grounded prompt containing context and instructions.

        Returns:
            str: The generated response.
        """
        # Use embedding service client to avoid duplicate client initialization
        client = self.embedding_service.client

        # Attempt generation with primary model, with graceful fallback
        models_to_try = [
            self.generation_model,
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-flash-latest",
            "gemini-3.5-flash",
            "gemini-3.6-flash",
        ]
        # Remove duplicates while preserving order
        models_to_try = list(dict.fromkeys(models_to_try))

        last_error = None
        for model in models_to_try:
            try:
                chat = client.chats.create(model=model)
                response = chat.send_message(prompt)
                if response and response.text:
                    return response.text.strip()
                return "No response text received from the model."
            except Exception as e:
                last_error = e
                continue

        raise RuntimeError(f"Gemini generation failed across attempted models: {last_error}")

    def ask(self, question: str, top_k: int = 3) -> Tuple[List[Dict], str]:
        """
        Executes the full RAG pipeline for a given question:
        1. Retrieval: retrieves relevant chunks.
        2. Prompt Assembly: builds the grounded prompt.
        3. Generation: sends prompt to Gemini and gets the answer.

        Args:
            question: User question.
            top_k: Number of context passages to retrieve.

        Returns:
            Tuple[List[Dict], str]: (retrieved_chunks, answer)
        """
        # 1. Retrieve
        retrieved_chunks = self.retrieve(question, top_k=top_k)

        if not retrieved_chunks:
            return [], "No relevant information could be retrieved from the indexed documents."

        # 2. Build grounded prompt
        prompt = self.build_grounded_prompt(question, retrieved_chunks)

        # 3. Generate answer
        answer = self.generate_answer(prompt)

        return retrieved_chunks, answer

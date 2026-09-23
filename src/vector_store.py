"""
vector_store.py
---------------
Manages local vector storage and semantic retrieval using ChromaDB.

Why a Vector Database?
----------------------
Traditional keyword searches (like Ctrl+F) match exact terms, but fail when a user
asks a question using synonyms or paraphrased concepts. ChromaDB stores high-dimensional
vector embeddings and performs Approximate Nearest Neighbor (ANN) search using cosine
distance, returning the most semantically relevant text passages regardless of exact wording.
"""

from pathlib import Path
from typing import Dict, List, Optional
import chromadb
from chromadb.config import Settings


class ChromaVectorStore:
    """
    Wrapper for ChromaDB persistent local vector storage.
    """

    def __init__(
        self,
        persist_directory: str = "data/chroma",
        collection_name: str = "rag_knowledge_base",
    ):
        """
        Initializes the ChromaDB persistent client and collection.

        Args:
            persist_directory: Local disk path where ChromaDB saves index files.
            collection_name: Name of the collection holding document vectors.
        """
        self.persist_path = Path(persist_directory)
        self.persist_path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        # Initialize persistent client (saves data to disk locally)
        self.client = chromadb.PersistentClient(
            path=str(self.persist_path),
            settings=Settings(anonymized_telemetry=False),
        )

        # Use cosine distance for semantic similarity ranking
        # Cosine distance ranges from 0.0 (identical direction) to 2.0 (opposite)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Returns the number of indexed chunks in the collection."""
        return self.collection.count()

    def is_empty(self) -> bool:
        """Returns True if the collection currently has no indexed chunks."""
        return self.count() == 0

    def contains_document(self, source_name: str) -> bool:
        """
        Checks whether chunks from a given document source already exist in the collection.

        Args:
            source_name: Name or path identifier of the source document.

        Returns:
            bool: True if chunks from this source are present.
        """
        if self.is_empty():
            return False

        try:
            results = self.collection.get(
                where={"source": source_name},
                limit=1,
            )
            return len(results.get("ids", [])) > 0
        except Exception:
            return False

    def add_chunks(
        self,
        chunks: List[Dict],
        embeddings: List[List[float]],
    ) -> int:
        """
        Stores document chunks and their corresponding embeddings in ChromaDB.
        Uses upsert to ensure idempotent insertion without duplicate errors.

        Args:
            chunks: List of chunk dictionaries containing 'id', 'text', and 'metadata'.
            embeddings: List of embedding vectors matching each chunk.

        Returns:
            int: Number of chunks indexed.

        Raises:
            ValueError: If chunks and embeddings lengths do not match or are empty.
        """
        if not chunks or not embeddings:
            raise ValueError("Both chunks and embeddings must be non-empty.")

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: Received {len(chunks)} chunks but {len(embeddings)} embeddings."
            )

        ids = [chunk["id"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [chunk.get("metadata", {}) for chunk in chunks]

        # Use upsert to handle new or re-indexed chunks seamlessly
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        return len(ids)

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 3,
    ) -> List[Dict]:
        """
        Searches ChromaDB for the most semantically relevant chunks given a query vector.

        Args:
            query_embedding: The embedding vector of the user's question.
            top_k: Number of most relevant chunks to retrieve (default: 3).

        Returns:
            List[Dict]: List of retrieved chunk dictionaries sorted by relevance, each with:
                - 'id': Chunk ID
                - 'text': Chunk text content
                - 'metadata': Associated metadata
                - 'distance': Cosine distance (lower means closer / more relevant)
                - 'similarity': Estimated similarity score (1.0 - distance)
        """
        total_items = self.count()
        if total_items == 0:
            return []

        # Bound top_k by the total number of indexed items
        effective_top_k = min(top_k, total_items)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=effective_top_k,
            include=["documents", "metadatas", "distances"],
        )

        retrieved: List[Dict] = []
        doc_list = results.get("documents", [[]])[0]
        meta_list = results.get("metadatas", [[]])[0]
        dist_list = results.get("distances", [[]])[0]
        id_list = results.get("ids", [[]])[0]

        for i in range(len(doc_list)):
            dist = dist_list[i] if i < len(dist_list) else None
            similarity = round(max(0.0, 1.0 - dist), 4) if dist is not None else None

            retrieved.append(
                {
                    "id": id_list[i] if i < len(id_list) else f"chunk_{i}",
                    "text": doc_list[i],
                    "metadata": meta_list[i] if i < len(meta_list) else {},
                    "distance": round(dist, 4) if dist is not None else None,
                    "similarity": similarity,
                }
            )

        return retrieved

    def reset(self) -> None:
        """Deletes all items in the collection for a clean slate."""
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as e:
            raise RuntimeError(f"Failed to reset vector collection: {e}") from e

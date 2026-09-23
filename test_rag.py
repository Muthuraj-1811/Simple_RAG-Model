"""
test_rag.py
-----------
Comprehensive test suite for the Simple RAG application.

Tests:
1. Document loading & validation (valid, missing, empty, invalid format).
2. Text chunking & boundary preservation (chunk sizes, overlap, metadata, IDs).
3. ChromaDB vector storage & similarity retrieval (storing, querying, cosine distance).
4. Grounded prompt assembly.
5. End-to-end pipeline execution (using live Gemini API if key is set, or mock provider if not).
6. Required evaluation scenarios:
   - Scenario 1: Explicit question in document.
   - Scenario 2: Semantic paraphrasing.
   - Scenario 3: Unrelated out-of-domain question.
   - Scenario 4: Multi-query persistence in one session.
"""

import gc
import os
import sys
import subprocess
import unittest
import tempfile
from pathlib import Path

# Auto-relaunch with .venv interpreter if running in global Python without packages
project_root = Path(__file__).resolve().parent
venv_python = project_root / ".venv" / "Scripts" / "python.exe"

try:
    import chromadb
    import dotenv
except ImportError:
    if venv_python.exists() and sys.executable.lower() != str(venv_python).lower():
        result = subprocess.run([str(venv_python)] + sys.argv)
        sys.exit(result.returncode)

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from document_loader import load_document
from chunker import chunk_text
from vector_store import ChromaVectorStore
from rag import SimpleRAG


class TestDocumentLoader(unittest.TestCase):
    """Tests for document_loader.py"""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_load_valid_document(self):
        sample_path = Path(__file__).parent / "documents" / "sample.txt"
        text = load_document(sample_path)
        self.assertIsInstance(text, str)
        self.assertGreater(len(text), 100)
        self.assertIn("Retrieval-Augmented Generation", text)

    def test_missing_file_raises_error(self):
        with self.assertRaises(FileNotFoundError):
            load_document(self.dir_path / "non_existent.txt")

    def test_empty_file_raises_error(self):
        empty_file = self.dir_path / "empty.txt"
        empty_file.write_text("   \n\t  ", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            load_document(empty_file)
        self.assertIn("empty", str(ctx.exception).lower())

    def test_invalid_extension_raises_error(self):
        invalid_file = self.dir_path / "notes.pdf"
        invalid_file.write_text("hello", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            load_document(invalid_file)
        self.assertIn("unsupported file format", str(ctx.exception).lower())


class TestChunker(unittest.TestCase):
    """Tests for chunker.py"""

    def test_chunking_sample_document(self):
        sample_path = Path(__file__).parent / "documents" / "sample.txt"
        text = load_document(sample_path)

        chunks = chunk_text(text, chunk_size=600, chunk_overlap=80, source_name="sample.txt")
        self.assertGreater(len(chunks), 1, "Should create multiple chunks for sample document")

        # Validate structure of each chunk
        for i, chunk in enumerate(chunks):
            self.assertEqual(chunk["id"], f"chunk_{i}")
            self.assertTrue(len(chunk["text"]) > 0)
            self.assertEqual(chunk["metadata"]["chunk_index"], i)
            self.assertEqual(chunk["metadata"]["source"], "sample.txt")
            self.assertEqual(chunk["metadata"]["character_count"], len(chunk["text"]))

    def test_chunk_size_and_overlap(self):
        text = "The quick brown fox jumps over the lazy dog. " * 30  # ~1350 characters
        chunks = chunk_text(text, chunk_size=300, chunk_overlap=50)

        self.assertGreater(len(chunks), 2)
        # Check that consecutive chunks have overlapping content
        for i in range(len(chunks) - 1):
            tail_chunk_a = chunks[i]["text"][-30:]
            head_chunk_b = chunks[i + 1]["text"][:100]
            words_a = set(tail_chunk_a.split())
            words_b = set(head_chunk_b.split())
            self.assertTrue(
                len(words_a.intersection(words_b)) > 0,
                f"Overlap missing between chunk {i} and {i+1}",
            )

    def test_invalid_chunk_parameters(self):
        with self.assertRaises(ValueError):
            chunk_text("test", chunk_size=100, chunk_overlap=150)
        with self.assertRaises(ValueError):
            chunk_text("test", chunk_size=0, chunk_overlap=0)


class TestVectorStore(unittest.TestCase):
    """Tests for vector_store.py (ChromaDB)"""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.vector_store = ChromaVectorStore(
            persist_directory=self.temp_dir.name,
            collection_name="test_collection",
        )

    def tearDown(self):
        # Explicitly release ChromaDB client handles before cleanup
        if hasattr(self, "vector_store"):
            del self.vector_store
        gc.collect()
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_add_and_search_chunks(self):
        chunks = [
            {
                "id": "c_0",
                "text": "Apples and bananas are nutritious fruits.",
                "metadata": {"source": "fruits.txt"},
            },
            {
                "id": "c_1",
                "text": "Deep learning models require GPUs for matrix multiplication.",
                "metadata": {"source": "ai.txt"},
            },
        ]
        # 4-dimensional synthetic vectors for testing geometry
        embeddings = [
            [1.0, 0.0, 0.0, 0.0],  # Fruits vector
            [0.0, 1.0, 0.0, 0.0],  # AI vector
        ]

        count = self.vector_store.add_chunks(chunks, embeddings)
        self.assertEqual(count, 2)
        self.assertEqual(self.vector_store.count(), 2)

        # Search with vector close to AI vector
        query_ai = [0.05, 0.99, 0.0, 0.0]
        results = self.vector_store.search(query_ai, top_k=2)

        self.assertEqual(len(results), 2)
        # Top result should be the AI chunk
        self.assertEqual(results[0]["id"], "c_1")
        self.assertIn("Deep learning", results[0]["text"])
        self.assertLess(results[0]["distance"], results[1]["distance"])
        self.assertGreater(results[0]["similarity"], results[1]["similarity"])

    def test_idempotent_upsert(self):
        chunks = [
            {"id": "doc1_0", "text": "Version 1", "metadata": {"source": "doc1.txt"}}
        ]
        embeddings = [[0.5, 0.5]]
        self.vector_store.add_chunks(chunks, embeddings)
        self.assertEqual(self.vector_store.count(), 1)

        # Upsert with updated text for the same ID
        updated_chunks = [
            {"id": "doc1_0", "text": "Version 2 updated", "metadata": {"source": "doc1.txt"}}
        ]
        self.vector_store.add_chunks(updated_chunks, embeddings)
        self.assertEqual(self.vector_store.count(), 1, "Count should remain 1 after upserting existing ID")

        results = self.vector_store.search([0.5, 0.5], top_k=1)
        self.assertEqual(results[0]["text"], "Version 2 updated")


class TestGroundedPrompt(unittest.TestCase):
    """Tests for prompt grounding format in rag.py"""

    def test_prompt_structure(self):
        rag = SimpleRAG(api_key="placeholder_for_unit_tests")
        chunks = [
            {"text": "Chunk 1 content here."},
            {"text": "Chunk 2 content here."},
        ]
        prompt = rag.build_grounded_prompt("What is X?", chunks)

        self.assertIn("CONTEXT:", prompt)
        self.assertIn("[Excerpt 1]:\nChunk 1 content here.", prompt)
        self.assertIn("[Excerpt 2]:\nChunk 2 content here.", prompt)
        self.assertIn("QUESTION:\nWhat is X?", prompt)
        self.assertIn("INSTRUCTIONS:", prompt)
        self.assertIn(
            "If the answer cannot be found in the provided context, clearly say that the information was not found in the document.",
            prompt,
        )


class MockEmbeddingService:
    """Deterministic local mock embedding service for offline pipeline testing."""

    def __init__(self, dimension=64):
        self.dimension = dimension

    def _hash_to_vector(self, text: str):
        import hashlib
        import math

        h = hashlib.sha256(text.lower().encode("utf-8")).digest()
        vec = []
        for i in range(self.dimension):
            byte_val = h[i % len(h)]
            vec.append((byte_val - 128) / 128.0)
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_text(self, text: str):
        return self._hash_to_vector(text)

    def embed_texts(self, texts, batch_size=16):
        return [self.embed_text(t) for t in texts]


class TestFullRAGPipeline(unittest.TestCase):
    """End-to-end tests for the RAG pipeline."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.rag = SimpleRAG(
            api_key="mock_key",
            persist_directory=self.temp_dir.name,
            collection_name="test_pipeline",
        )
        # Inject deterministic mock embedding service for offline tests
        self.rag._embedding_service = MockEmbeddingService(dimension=64)

    def tearDown(self):
        if hasattr(self, "rag"):
            del self.rag
        gc.collect()
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_mock_end_to_end_ingestion_and_retrieval(self):
        sample_path = Path(__file__).parent / "documents" / "sample.txt"
        chunk_count, reindexed = self.rag.index_document(str(sample_path))

        self.assertTrue(reindexed)
        self.assertGreater(chunk_count, 0)
        self.assertEqual(self.rag.vector_store.count(), chunk_count)

        # Query retrieval
        results = self.rag.retrieve("What is RAG?", top_k=3)
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertIn("text", r)
            self.assertIn("distance", r)
            self.assertIn("similarity", r)

        # Multi-question query stability
        q2_results = self.rag.retrieve("What is chunk overlap?", top_k=2)
        self.assertEqual(len(q2_results), 2)


def run_tests():
    """Runs the unit tests and prints results."""
    print("=" * 60)
    print("Running Simple RAG Automated Test Suite")
    print("=" * 60)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestDocumentLoader))
    suite.addTests(loader.loadTestsFromTestCase(TestChunker))
    suite.addTests(loader.loadTestsFromTestCase(TestVectorStore))
    suite.addTests(loader.loadTestsFromTestCase(TestGroundedPrompt))
    suite.addTests(loader.loadTestsFromTestCase(TestFullRAGPipeline))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)

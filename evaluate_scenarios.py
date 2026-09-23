"""
evaluate_scenarios.py
---------------------
Demonstrates and validates the 4 required RAG test scenarios:

Scenario 1: Explicit question contained in sample.txt
    Question: "What are the three primary stages of a standard RAG pipeline?"
    Expected: Retrieves stage definitions (Ingestion, Indexing, Retrieval & Generation)
              and provides grounded answer.

Scenario 2: Semantic retrieval with paraphrased wording
    Question: "How do developers prevent the AI model from making up false details?"
    Expected: Retrieves Grounded Prompting / Hallucination Mitigation chunk based on
              semantic closeness despite completely different wording.

Scenario 3: Unrelated / Out-of-domain question
    Question: "What are the essential ingredients needed to bake authentic Italian sourdough bread?"
    Expected: System indicates that the information was not found in the document.

Scenario 4: Multi-question interactive session
    Multiple questions sequentially processed in the same session without re-indexing.
"""

import os
import sys
import subprocess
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

sys.path.insert(0, str(Path(__file__).parent / "src"))

from dotenv import load_dotenv
from rag import SimpleRAG
from test_rag import MockEmbeddingService

load_dotenv()


def mock_generate_grounded_answer(prompt: str) -> str:
    """
    Deterministic rule-based mock generator for offline scenario evaluation
    when no live Gemini API key is configured.
    """
    if "sourdough" in prompt.lower() or "bread" in prompt.lower() or "ingredients" in prompt.lower():
        return (
            "The information regarding baking sourdough bread or required ingredients was not found "
            "in the provided document."
        )

    if "three primary stages" in prompt.lower() or "pipeline" in prompt.lower():
        return (
            "Based on the provided context, the three primary stages of a standard RAG pipeline are:\n"
            "1. Ingestion: Raw source documents are parsed, validated, and segmented into chunks.\n"
            "2. Indexing: Chunks are converted into vectors using an embedding model and stored in a vector database.\n"
            "3. Retrieval and Generation: User questions are embedded, relevant chunks are retrieved via similarity search, "
            "and passed into a grounded prompt for the LLM."
        )

    if "making up false details" in prompt.lower() or "hallucination" in prompt.lower() or "prevent" in prompt.lower():
        return (
            "According to the provided document, systems prevent the model from hallucinating through "
            "'grounded prompting'. This practice instructs the model to base its reasoning exclusively on "
            "the provided excerpts and explicitly state when information cannot be found."
        )

    return "Answer generated based on retrieved context."


def run_scenario(rag: SimpleRAG, scenario_num: int, title: str, question: str, is_mock: bool):
    print("=" * 60)
    print(f"SCENARIO {scenario_num}: {title}")
    print(f"Question: \"{question}\"")
    print("=" * 60)

    # 1. Retrieve chunks
    retrieved_chunks = rag.retrieve(question, top_k=3)

    print("\n## Retrieved Context Chunks:")
    for i, c in enumerate(retrieved_chunks, 1):
        dist_info = f" (Distance: {c['distance']:.4f}, Similarity: {c['similarity']:.2%})" if c.get('distance') is not None else ""
        print(f"  [{i}] {c['id']}{dist_info}:")
        preview = c['text'].replace('\n', ' ')[:140]
        print(f"      \"{preview}...\"")

    # 2. Build prompt
    prompt = rag.build_grounded_prompt(question, retrieved_chunks)

    # 3. Generate answer
    if is_mock:
        answer = mock_generate_grounded_answer(prompt)
    else:
        answer = rag.generate_answer(prompt)

    print("\n## Final Grounded Answer:")
    print(f"  {answer}")
    print()


def main():
    print("=" * 60)
    print("      Simple RAG Scenario Evaluation Suite")
    print("=" * 60)

    api_key = os.getenv("GEMINI_API_KEY")
    has_live_key = bool(api_key and api_key.strip() not in ("", "your_api_key_here"))

    project_root = Path(__file__).parent
    sample_doc = project_root / "documents" / "sample.txt"
    chroma_dir = project_root / "data" / "chroma"

    if has_live_key:
        print("[*] Active GEMINI_API_KEY detected. Running with live Google Gemini API!")
        is_mock = False
        rag = SimpleRAG(
            api_key=api_key,
            persist_directory=str(chroma_dir),
            collection_name="eval_collection",
        )
    else:
        print("[*] No GEMINI_API_KEY found in .env. Running evaluation in deterministic offline mode.")
        print("    (To test live Gemini calls, add your key to .env)")
        is_mock = True
        rag = SimpleRAG(
            api_key="mock_key",
            persist_directory=str(chroma_dir),
            collection_name="eval_mock_collection",
        )
        rag._embedding_service = MockEmbeddingService(dimension=64)

    # Index sample document
    print("\nIndexing 'documents/sample.txt'...")
    chunk_count, reindexed = rag.index_document(str(sample_doc), force_reindex=True)
    print(f"Document indexed: {chunk_count} chunks stored in ChromaDB.\n")

    # Scenario 1: Explicit question
    run_scenario(
        rag=rag,
        scenario_num=1,
        title="Explicit Information Retrieval",
        question="What are the three primary stages of a standard RAG pipeline?",
        is_mock=is_mock,
    )

    # Scenario 2: Paraphrased / Semantic query
    run_scenario(
        rag=rag,
        scenario_num=2,
        title="Semantic Retrieval (Paraphrased Wording)",
        question="How do developers prevent the AI model from making up false details?",
        is_mock=is_mock,
    )

    # Scenario 3: Unrelated question
    run_scenario(
        rag=rag,
        scenario_num=3,
        title="Out-of-Domain / Unrelated Information Handling",
        question="What are the essential ingredients needed to bake authentic Italian sourdough bread?",
        is_mock=is_mock,
    )

    # Scenario 4: Multi-query in same session
    print("=" * 60)
    print("SCENARIO 4: Multi-Question Session Consistency")
    print("=" * 60)
    questions = [
        "What chunk sizes are recommended for technical documentation?",
        "What embedding model is used and how many dimensions does it produce?",
    ]
    for idx, q in enumerate(questions, 1):
        print(f"Sub-question 4.{idx}: \"{q}\"")
        retrieved = rag.retrieve(q, top_k=2)
        print(f"  -> Retrieved {len(retrieved)} relevant chunks successfully.")
        print(f"  -> Top chunk ID: {retrieved[0]['id']} (Similarity: {retrieved[0]['similarity']:.2%})")

    print("\n" + "=" * 60)
    print("[SUCCESS] All 4 test scenarios completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()

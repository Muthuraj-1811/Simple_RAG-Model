"""
chunker.py
----------
Responsible for splitting raw document text into smaller, overlapping chunks.

Why is Chunking Important in RAG?
---------------------------------
1. Context Window & Relevance: Embedding an entire 50-page document into one vector
   dilutes specific details. Splitting text into smaller segments allows the retrieval
   system to pinpoint the exact paragraphs relevant to the user's question.
2. Continuity via Overlap: Using an overlap (e.g., 50-100 characters) ensures that
   concepts crossing chunk boundaries are not cut in half, preserving semantic context.
"""

from typing import Dict, List, Optional


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    source_name: Optional[str] = None,
) -> List[Dict]:
    """
    Splits text into chunks, respecting paragraph structure and sentence boundaries.

    Args:
        text: The raw document text to be chunked.
        chunk_size: Maximum target number of characters per chunk (default 800).
        chunk_overlap: Target number of characters shared between adjacent chunks (default 100).
        source_name: Optional identifier/filename of the source document for metadata.

    Returns:
        List[Dict]: A list of chunk dictionaries, each containing:
            - "id": A unique string identifier (e.g. 'chunk_0')
            - "text": The textual content of the chunk
            - "metadata": Metadata including chunk index, character count, and source

    Raises:
        ValueError: If chunk_size <= 0 or chunk_overlap >= chunk_size.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}")

    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap cannot be negative, got {chunk_overlap}")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly smaller than chunk_size ({chunk_size})"
        )

    text = text.strip()
    if not text:
        return []

    # If the text has natural paragraph breaks, segment by paragraphs
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks: List[Dict] = []
    chunk_index = 0

    if len(paragraphs) > 1:
        current_paragraphs: List[str] = []
        current_length = 0

        for para in paragraphs:
            # If paragraph itself is larger than chunk_size, treat as standalone chunk
            if len(para) > chunk_size:
                if current_paragraphs:
                    chunk_content = "\n\n".join(current_paragraphs)
                    chunks.append(
                        {
                            "id": f"chunk_{chunk_index}",
                            "text": chunk_content,
                            "metadata": {
                                "chunk_index": chunk_index,
                                "character_count": len(chunk_content),
                                "source": source_name or "unknown",
                            },
                        }
                    )
                    chunk_index += 1
                    current_paragraphs = []
                    current_length = 0

                chunks.append(
                    {
                        "id": f"chunk_{chunk_index}",
                        "text": para,
                        "metadata": {
                            "chunk_index": chunk_index,
                            "character_count": len(para),
                            "source": source_name or "unknown",
                        },
                    }
                )
                chunk_index += 1
                continue

            if current_length + len(para) + 2 <= chunk_size or not current_paragraphs:
                current_paragraphs.append(para)
                current_length += len(para) + 2
            else:
                chunk_content = "\n\n".join(current_paragraphs)
                chunks.append(
                    {
                        "id": f"chunk_{chunk_index}",
                        "text": chunk_content,
                        "metadata": {
                            "chunk_index": chunk_index,
                            "character_count": len(chunk_content),
                            "source": source_name or "unknown",
                        },
                    }
                )
                chunk_index += 1

                # Include tail of previous chunk for overlap/continuity if available
                overlap_text = current_paragraphs[-1] if len(current_paragraphs[-1]) <= chunk_overlap else ""
                if overlap_text and overlap_text != para and (len(overlap_text) + len(para) + 2 <= chunk_size):
                    current_paragraphs = [overlap_text, para]
                    current_length = len(overlap_text) + len(para) + 2
                else:
                    current_paragraphs = [para]
                    current_length = len(para)

        if current_paragraphs:
            chunk_content = "\n\n".join(current_paragraphs)
            chunks.append(
                {
                    "id": f"chunk_{chunk_index}",
                    "text": chunk_content,
                    "metadata": {
                        "chunk_index": chunk_index,
                        "character_count": len(chunk_content),
                        "source": source_name or "unknown",
                    },
                }
            )

    else:
        # Fallback character-window chunking for single monolithic paragraphs
        text_len = len(text)
        start = 0

        while start < text_len:
            end = start + chunk_size
            if end < text_len:
                # Snap to whitespace boundary
                boundary = -1
                for i in range(end, max(start, end - 60), -1):
                    if text[i].isspace():
                        boundary = i
                        break
                if boundary != -1:
                    end = boundary

            chunk_content = text[start:end].strip()
            if chunk_content:
                chunks.append(
                    {
                        "id": f"chunk_{chunk_index}",
                        "text": chunk_content,
                        "metadata": {
                            "chunk_index": chunk_index,
                            "character_count": len(chunk_content),
                            "source": source_name or "unknown",
                        },
                    }
                )
                chunk_index += 1

            next_start = end - chunk_overlap
            if next_start <= start:
                next_start = end
            start = next_start

    return chunks

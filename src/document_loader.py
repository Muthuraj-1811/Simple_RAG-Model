"""
document_loader.py
------------------
Responsible for loading text files, validating file existence and content,
and returning clean, normalized text for downstream processing in the RAG pipeline.
"""

from pathlib import Path
from typing import Union


def load_document(file_path: Union[str, Path]) -> str:
    """
    Loads and validates a text document from the specified path.

    Steps performed:
    1. Validates that the file exists and is a regular file.
    2. Ensures the file has a supported format (.txt).
    3. Reads the file contents using UTF-8 encoding.
    4. Validates that the file is not empty or composed solely of whitespace.
    5. Returns clean, normalized text.

    Args:
        file_path: Path to the text document (str or Path object).

    Returns:
        str: The clean content of the document.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is empty or not a supported file type.
        IOError: If an error occurs during reading.
    """
    path = Path(file_path)

    # 1. Validate file existence
    if not path.exists():
        raise FileNotFoundError(f"Document not found at: '{path.resolve()}'")

    if not path.is_file():
        raise ValueError(f"Path is not a regular file: '{path.resolve()}'")

    # 2. Validate file extension (TXT files)
    if path.suffix.lower() != ".txt":
        raise ValueError(
            f"Unsupported file format '{path.suffix}'. Currently, only '.txt' files are supported."
        )

    # 3. Read file content safely with UTF-8 encoding
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # Fallback with error handling for non-standard encodings
        try:
            content = path.read_text(encoding="latin-1")
        except Exception as e:
            raise IOError(f"Could not decode file '{path.name}': {e}") from e
    except Exception as e:
        raise IOError(f"Error reading file '{path.name}': {e}") from e

    # 4. Validate that content is not empty
    cleaned_content = content.strip()
    if not cleaned_content:
        raise ValueError(f"Document at '{path.name}' is empty or contains only whitespace.")

    return cleaned_content

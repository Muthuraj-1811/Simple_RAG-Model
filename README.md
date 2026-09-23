# Simple RAG Assistant

A lightweight, beginner-friendly, educational Retrieval-Augmented Generation (RAG) system built in Python using Google Gemini and ChromaDB.

---

## 1. Project Overview

The **Simple RAG Assistant** allows users to ground a generative AI model (Google Gemini) in private or domain-specific text documents. Instead of relying solely on the pre-trained weights of the model—which can hallucinate or lack access to your specific notes—this application dynamically discovers relevant passages from your document and injects them as factual context into the prompt before generating an answer.

### Key Capabilities:
- **Direct Document Loading**: Ingests and validates `.txt` documents.
- **Intelligent Chunking**: Splits large documents into overlapping passages with word boundary detection.
- **Semantic Vector Embeddings**: Converts text chunks into mathematical vectors using Google's `text-embedding-004`.
- **Persistent Local Vector Storage**: Stores and indexes vectors locally on disk using ChromaDB without external servers.
- **Observable Retrieval**: Displays the retrieved passages along with similarity and cosine distance scores before answering.
- **Grounded Answer Generation**: Uses Google's `gemini-2.5-flash` model with strict grounding instructions to prevent hallucinations.
- **Interactive Multi-Turn CLI**: Supports questioning over multiple turns in a single terminal session.

---

## 2. Architecture

The complete RAG pipeline consists of the following data flow:

```
[ Raw Document (.txt) ]
          │
          ▼
   1. Text Extraction (src/document_loader.py)
          │
          ▼
   2. Overlapping Chunking (src/chunker.py)
          │
          ▼
   3. Embedding Generation (src/embeddings.py) ──> Google Gemini (text-embedding-004)
          │
          ▼
   4. Local Vector Storage (src/vector_store.py) ─> ChromaDB (data/chroma/)
          │
─────────────────────────────────────────────────────────────────────────────
          │ (At Query Time)
          ▼
   5. User Question ──> Embed Question ──> ChromaDB Similarity Search
          │
          ▼
   6. Top-K Relevant Context Chunks
          │
          ▼
   7. Grounded Prompt Assembly (src/rag.py)
          │
          ▼
   8. Generative LLM (gemini-2.5-flash)
          │
          ▼
   9. Observable Output & Grounded Answer (src/main.py)
```

---

## 3. Technologies Used

| Technology | Purpose & Justification |
| :--- | :--- |
| **Python (3.10+)** | The universal standard for AI and data applications, providing clean syntax and rich library support. |
| **Google Gemini API (`google-genai`)** | Google's current official GenAI SDK providing state-of-the-art embedding and high-speed generative models (`gemini-2.5-flash`). |
| **Google `text-embedding-004`** | High-performance embedding model that projects text into 768-dimensional semantic vector space. |
| **ChromaDB** | An open-source, lightweight vector database running embedded in Python. Persists vector indexes locally to disk without requiring Docker, cloud services, or database servers. |
| **python-dotenv** | Manages sensitive environment variables (such as `GEMINI_API_KEY`) from a local `.env` file, keeping secrets out of code and version control. |

*Note: This project intentionally avoids heavy RAG orchestration frameworks (e.g., LangChain, LlamaIndex) so beginners can see and understand every step of the RAG pipeline.*

---

## 4. Installation (Windows)

Follow these steps in PowerShell or Command Prompt:

### 1. Open Terminal and Navigate to Project Directory
```powershell
cd "e:\Simple Rag"
```

### 2. Create a Virtual Environment
```powershell
python -m venv .venv
```

### 3. Activate the Virtual Environment
On Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```
*(If PowerShell restricts script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or activate via Command Prompt: `.venv\Scripts\activate.bat`)*

### 4. Install Dependencies
```powershell
pip install -r requirements.txt
```

---

## 5. Environment Setup

1. Copy the template `.env.example` file to create your own `.env` file:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Open `.env` in any text editor:
   ```powershell
   notepad .env
   ```
3. Set your Google Gemini API key:
   ```env
   GEMINI_API_KEY=AIzaSy...YourActualKeyHere
   ```
   > **How to get an API key**: You can generate a free Gemini API key from [Google AI Studio](https://aistudio.google.com/).

---

## 6. Running the Application

Ensure your virtual environment is active, then launch the interactive CLI:

```powershell
python src/main.py
```

### Expected Startup Output:
```text
=============================================
        Simple RAG Assistant
=============================================

Loading document...
Creating chunks...
Generating embeddings...
Indexing document...
Indexed 10 chunks successfully into ChromaDB.

Ready.
Type your question below, or type 'exit' to quit.

Ask a question:
>
```

To exit the application, simply type `exit` or `quit`.

---

## 7. Example Questions to Try

The provided `documents/sample.txt` includes detailed technical information about AI engineering, RAG, chunking, and vector databases. You can test the following questions:

### 1. Explicit Fact Lookup
> *Question*: "What are the three primary stages of a standard RAG pipeline?"  
> *Tests*: Verifies exact fact retrieval (Ingestion, Indexing, Retrieval & Generation).

### 2. Semantic Paraphrase (Different Wording)
> *Question*: "How do developers prevent the AI model from making up false details?"  
> *Tests*: Verifies semantic retrieval (identifies the "Grounded Prompting and Hallucination Mitigation" passage without using the word "hallucination").

### 3. Best Practice Inquiries
> *Question*: "What chunk sizes and overlap values are recommended for technical documentation?"  
> *Tests*: Retrieves specific numerical recommendations (500–800 characters with 50–100 character overlap).

### 4. Embedding & Database Specifications
> *Question*: "What embedding model is used and how many vector dimensions does it produce?"  
> *Tests*: Retrieves details regarding Google's `text-embedding-004` (768 dimensions).

### 5. Out-of-Domain Negative Test
> *Question*: "What are the essential ingredients needed to bake authentic Italian sourdough bread?"  
> *Tests*: Verifies grounded prompting constraints (the assistant will honestly reply that the information is not in the document, rather than hallucinating a recipe).

---

## 8. How RAG Works

Large Language Models (LLMs) are frozen in time: their knowledge is fixed to the date their training data was compiled. When asked about company policies, private notes, or recently published articles, a raw LLM will either guess or produce plausible-sounding untruths (**hallucinations**).

**Retrieval-Augmented Generation (RAG)** solves this through three intuitive steps:

1. **Ingestion & Indexing (Preparation)**:
   We break our private text into bite-sized segments (chunks), calculate their mathematical "meaning" as vectors (embeddings), and store them in an index (ChromaDB).
2. **Retrieval (At Query Time)**:
   When a user asks a question, we translate the question into a vector and find the top 3 chunks whose vectors point in the closest direction.
3. **Augmentation & Generation (At Answer Time)**:
   We paste the retrieved chunks right into the prompt sent to Gemini, instructing it: *"Answer the question using ONLY this provided context."*

The LLM acts as an intelligent reading assistant: it reads the provided excerpts and writes a fluent, grounded answer.

---

## 9. RAG vs Normal LLM

```
┌────────────────────────────────────────────────────────┐
│                      NORMAL LLM                        │
└────────────────────────────────────────────────────────┘
 Question ───────► [ LLM Knowledge Weights ] ───────► Answer
                   (Subject to cutoff dates,
                    hallucinations, and no private data)

┌────────────────────────────────────────────────────────┐
│                   RAG-POWERED SYSTEM                   │
└────────────────────────────────────────────────────────┘
 Question ───────► Embed Question
                        │
                        ▼
                 Vector Database (ChromaDB)
                        │ (Semantic search)
                        ▼
                 Relevant Context Chunks
                        │
                        ▼
 Context + Question ─► [ LLM ] ─────────────────────► Grounded Answer
                       (Factual, cited, up-to-date, verifiable)
```

---

## 10. Educational Guide: How Each Part Works

### 1. Document
The raw material of knowledge. In this system, it is a plain UTF-8 text file (`documents/sample.txt`).

### 2. Chunk
Large documents cannot be fed into similarity search as a single block because the specific meaning gets diluted. Dividing the text into 500–800 character windows preserves localized thoughts. An overlap of 50–100 characters ensures ideas spanning across chunk borders are not abruptly severed.

### 3. Embedding
Computers cannot compute similarity using raw letters. An embedding model (`text-embedding-004`) transforms words into a coordinate list of 768 decimal numbers. Sentences with similar meanings produce vectors that point in nearly identical directions in vector space.

### 4. Vector Database
Traditional relational databases (like SQLite or Postgres) excel at exact string matches (`WHERE text LIKE '%RAG%'`), but cannot measure semantic similarity. ChromaDB is optimized to index vectors and execute high-speed nearest-neighbor searches in milliseconds.

### 5. Similarity Search
ChromaDB compares the angle between the question vector and all document chunk vectors using **cosine distance**:
$$\text{Cosine Distance} = 1 - \frac{A \cdot B}{\|A\| \|B\|}$$
A distance of $0.0$ signifies identical direction, while values closer to $1.0$ represent orthogonal or unrelated topics.

### 6. Retrieval
The phase where ChromaDB ranks all chunks by distance and returns the top-$k$ (e.g. 3) most relevant passages.

### 7. Context
The retrieved textual passages passed to the prompt. Context provides the factual anchor for the LLM.

### 8. Generation
Gemini LLM takes the context and the user query, synthesizes the facts into a readable response, and filters out irrelevant details.

### 9. RAG
The combination of retrieval and generation. Retrieval provides **facts**; generation provides **fluency and comprehension**.

---

## 11. Limitations

While this beginner-friendly implementation is robust, real-world RAG systems encounter practical challenges:

1. **Retrieval Quality**: If the similarity search fails to retrieve the correct chunk, the generation step cannot produce the correct answer ("garbage in, garbage out").
2. **Chunk Size Trade-Offs**: Chunks that are too small lose context; chunks that are too large dilute semantic focus.
3. **Single Document Support**: This simple implementation defaults to `.txt` files; processing PDFs, DOCX, or scanned documents requires OCR and layout-aware parsers.
4. **Token Limits & Cost**: Every query sends chunks into the LLM context, consuming API tokens.
5. **No Conversational Memory**: Each question is evaluated independently without tracking previous dialogue turns.

---

## 12. Future Improvements (Ideas to Explore)

*These features are not implemented in this starter project, but represent great next steps:*
- **PDF & Office Support**: Add `pypdf` or `pdfplumber` to extract text from PDFs.
- **Web API**: Wrap the RAG logic in a FastAPI service with endpoints (`/index`, `/query`).
- **Web UI**: Add a modern frontend (Streamlit, Gradio, or React) for browser access.
- **Reranking**: Use a Cross-Encoder reranker (such as Cohere or BGE Reranker) to refine ChromaDB's top-k results before sending to Gemini.
- **Hybrid Search**: Combine BM25 keyword search with dense vector embeddings to handle acronyms and technical IDs.
- **Multi-Document Metadata Filtering**: Enable querying across specific categories, authors, or dates.
- **Conversation Memory**: Track chat history so users can ask follow-up questions ("What was the second stage again?").

---

## 13. Security Best Practices

- **Never hardcode API keys**: Keep your API key strictly inside `.env`.
- **Never commit `.env`**: `.gitignore` is pre-configured to ignore `.env`, `.venv`, and `data/chroma/`.
- **Inspect Error Output**: Ensure API keys are never printed in console logs or exception traces.

# AI Student Exam Assistant

A Retrieval-Augmented Generation (RAG) application that lets students upload PDF study materials and ask questions about them. The app retrieves relevant passages from the uploaded PDFs and uses a Groq-hosted LLM to produce an answer grounded in those passages.

## Features

- Upload one or more PDF files.
- Extract PDF text and split it into overlapping chunks.
- Generate semantic embeddings with `all-MiniLM-L6-v2`.
- Store and search embeddings using FAISS.
- Retrieve the three most relevant chunks for a question.
- Generate answers with Groq and Llama 3.3.
- Display source PDF names and page numbers.
- Keep the API key out of source control.

## Architecture

```text
PDF upload
   |
   v
PDF text extraction (PyPDFLoader)
   |
   v
Text chunking (RecursiveCharacterTextSplitter)
   |
   v
Embedding generation (Sentence Transformers)
   |
   v
FAISS vector index
   |
Student question
   |
   v
Similarity retrieval (top 3 chunks)
   |
   v
Prompt + retrieved context
   |
   v
Groq API (Llama 3.3)
   |
   v
Answer displayed in Streamlit + source references
```

## Requirements

- Python 3.10–3.12
- Git
- A Groq API key

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ai-student-exam-assistant.git
cd ai-student-exam-assistant
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\\Scripts\\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```cmd
.venv\\Scripts\\activate.bat
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Get a Groq API key

Create an API key from [Groq Console](https://console.groq.com/keys).

You can paste the key into the password field in the app sidebar. Alternatively, set it as an environment variable.

Windows PowerShell:

```powershell
$env:GROQ_API_KEY="your_actual_key"
```

macOS/Linux:

```bash
export GROQ_API_KEY="your_actual_key"
```

Never commit your real API key or `.env` file to GitHub.

### 5. Start the app

```bash
streamlit run app.py
```

The app will open in your browser, usually at `http://localhost:8501`.

## How it works

1. **Ingestion:** Uploaded PDFs are temporarily written to disk and read page by page using `PyPDFLoader`.
2. **Chunking:** `RecursiveCharacterTextSplitter` divides page text into chunks of 500 characters with 50 characters of overlap. Overlap helps preserve context across chunk boundaries.
3. **Embedding:** Sentence Transformers converts each chunk into a numerical vector.
4. **Indexing:** FAISS stores the vectors and supports efficient similarity search.
5. **Retrieval:** The student's question is embedded and compared with the indexed chunks. The three most relevant chunks are selected.
6. **Generation:** The retrieved text and question are sent to the Groq-hosted Llama model. The prompt instructs the model to answer only from the supplied context and acknowledge when the context is insufficient.

## Project structure

```text
ai-student-exam-assistant/
├── app.py
├── src/
│   ├── __init__.py
│   └── rag_pipeline.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Configuration

The default model is `llama-3.3-70b-versatile`. To use another model available to your Groq account, set `GROQ_MODEL` to its current model ID.

Chunk size, overlap, embedding model, and retrieval count are defined near the top of `src/rag_pipeline.py`.

## Limitations

- This version processes PDFs with extractable text. Scanned PDFs may require OCR before ingestion.
- The FAISS index is held in Streamlit session state and is rebuilt when documents are processed. It is not persisted between app sessions.
- Answers depend on the quality and coverage of the uploaded documents and retrieved chunks.
- Groq model availability and rate limits can change; check the Groq Console if a model ID is no longer available.

## Git workflow

```bash
git add .
git commit -m "Build AI Student Exam Assistant RAG application"
git push
```

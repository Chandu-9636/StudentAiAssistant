import os
import tempfile
from typing import Iterable

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
RETRIEVER_K = 3
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

def get_embeddings():
    """Load the sentence-transformer model used to embed document chunks."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

def _load_uploaded_pdfs(uploaded_files: Iterable):
    documents = []
    for uploaded_file in uploaded_files:
        suffix = ".pdf"
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            pages = PyPDFLoader(temp_path).load()
            for page in pages:
                page.metadata["source"] = uploaded_file.name
            documents.extend(pages)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    if not documents:
        raise ValueError("No readable PDF pages were found.")
    return documents

def build_vector_store(uploaded_files):
    """Extract PDFs, split text into overlapping chunks, and index them in FAISS."""
    documents = _load_uploaded_pdfs(uploaded_files)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("The PDFs did not contain extractable text.")

    return FAISS.from_documents(chunks, get_embeddings())

def answer_question(vector_store, question: str, groq_api_key: str | None = None):
    """Retrieve relevant chunks and ask Groq's LLM to answer from that context."""
    api_key = groq_api_key or os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Enter a Groq API key in the sidebar or set the GROQ_API_KEY environment variable.")

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVER_K},
    )
    relevant_docs = retriever.invoke(question)
    if not relevant_docs:
        return {
            "answer": "I couldn't find relevant information in the uploaded documents.",
            "sources": [],
        }

    context_parts = []
    sources = []
    seen_sources = set()

    for doc in relevant_docs:
        source = doc.metadata.get("source", "Unknown PDF")
        page = doc.metadata.get("page")
        page_number = page + 1 if isinstance(page, int) else "Unknown"
        context_parts.append(
            f"[Source: {source}, page: {page_number}]\n{doc.page_content}"
        )
        source_label = f"{source} — page {page_number}"
        if source_label not in seen_sources:
            sources.append(source_label)
            seen_sources.add(source_label)

    context = "\n\n".join(context_parts)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an AI study assistant. Answer the student's question using only
the supplied context from their uploaded study documents.

If the context does not contain the answer, clearly say that the uploaded material
does not provide enough information. Do not invent facts or pretend to have found
information that is absent. Explain concepts in clear, student-friendly language.
You may organize explanations with short headings or bullet points.

Context:
{context}""",
        ),
        ("human", "{question}"),
    ])

    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
        api_key=api_key,
        temperature=0,
    )
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    return {"answer": answer, "sources": sources}

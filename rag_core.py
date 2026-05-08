from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import StructuredTool
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer


@dataclass
class DocumentChunk:
    text: str
    source: str
    page: int
    chunk_id: int


@dataclass
class RetrievalResult:
    chunk: DocumentChunk
    score: float


@dataclass
class AnswerResult:
    answer: str
    citations: list[str]
    trace: list[str]
    used_web_fallback: bool = False


class SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str) -> None:
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()


class RagIndex:
    def __init__(self, embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.embedding_model = SentenceTransformerEmbeddings(embedding_model_name)
        self.chunks: list[DocumentChunk] = []
        self.vector_store: FAISS | None = None
        self.retriever_tool = StructuredTool.from_function(
            func=self.retrieve_context,
            name="retrieve_pdf_context",
            description="Retrieve relevant passages from uploaded PDFs with source and page metadata.",
        )

    def build(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        if not chunks:
            self.vector_store = None
            return

        documents = [
            Document(
                page_content=chunk.text,
                metadata={
                    "source": chunk.source,
                    "page": chunk.page,
                    "chunk_id": chunk.chunk_id,
                },
            )
            for chunk in chunks
        ]
        self.vector_store = FAISS.from_documents(documents, self.embedding_model)

    def search(self, query: str, k: int = 5) -> list[RetrievalResult]:
        if self.vector_store is None or not self.chunks:
            return []

        results: list[RetrievalResult] = []
        for document, score in self.vector_store.similarity_search_with_score(query, k=min(k, len(self.chunks))):
            results.append(
                RetrievalResult(
                    chunk=DocumentChunk(
                        text=document.page_content,
                        source=str(document.metadata.get("source", "uploaded.pdf")),
                        page=int(document.metadata.get("page", 0)),
                        chunk_id=int(document.metadata.get("chunk_id", -1)),
                    ),
                    score=float(score),
                )
            )
        return results

    def retrieve_context(self, query: str, k: int = 5) -> str:
        return format_context(self.search(query, k=k))


def extract_pdf_chunks(uploaded_files: Iterable, chunk_size: int = 900, overlap: int = 150) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    chunk_id = 0

    for uploaded_file in uploaded_files:
        reader = PdfReader(uploaded_file)
        source_name = getattr(uploaded_file, "name", "uploaded.pdf")
        for page_index, page in enumerate(reader.pages, start=1):
            text = " ".join((page.extract_text() or "").split())
            for chunk_text in chunk_text_with_overlap(text, chunk_size=chunk_size, overlap=overlap):
                chunks.append(DocumentChunk(text=chunk_text, source=source_name, page=page_index, chunk_id=chunk_id))
                chunk_id += 1

    return chunks


def chunk_text_with_overlap(text: str, chunk_size: int, overlap: int) -> list[str]:
    if not text:
        return []
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def generate_answer(question: str, retrieved: list[RetrievalResult], web_context: str | None = None) -> AnswerResult:
    trace = [
        "Parsed uploaded PDFs and preserved page metadata.",
        "Used a LangChain retriever tool over the FAISS vector store.",
        f"Selected {len(retrieved)} relevant document chunks for synthesis.",
        "Built a grounded LangChain prompt for the final answer.",
    ]

    if not retrieved and not web_context:
        return AnswerResult(
            answer="I could not find enough evidence in the uploaded PDFs to answer that question.",
            citations=[],
            trace=trace,
        )

    context = format_context(retrieved)
    prompt = build_prompt(question, context, web_context)
    answer = call_llm(prompt)
    citations = sorted({f"{item.chunk.source}, page {item.chunk.page}" for item in retrieved})

    if is_llm_unavailable_answer(answer):
        trace.append("LLM quota or availability issue detected; returned extractive evidence fallback.")
        answer = build_extractive_fallback(retrieved, web_context)

    return AnswerResult(
        answer=answer,
        citations=citations,
        trace=trace,
        used_web_fallback=bool(web_context and not retrieved),
    )


def format_context(retrieved: list[RetrievalResult]) -> str:
    parts = []
    for idx, result in enumerate(retrieved, start=1):
        chunk = result.chunk
        parts.append(f"[Source {idx}: {chunk.source}, page {chunk.page}, score {result.score:.3f}]\n{chunk.text}")
    return "\n\n".join(parts)


def build_prompt(question: str, context: str, web_context: str | None = None) -> str:
    fallback = f"\nExternal web context:\n{web_context}" if web_context else ""
    template = PromptTemplate.from_template(
        """You are an Open Knowledge Assistant. Answer only from the supplied context.

Rules:
- Cite the PDF filename and page number for every factual claim based on PDF context.
- If the PDF context is insufficient, say so clearly.
- If external web context is supplied, label it as web fallback evidence.
- Do not invent citations.

Question:
{question}

PDF context:
{context}
{fallback}

Answer:
"""
    )
    return template.format(
        question=question,
        context=context or "No relevant PDF context found.",
        fallback=fallback,
    )


def is_llm_unavailable_answer(answer: str) -> bool:
    markers = [
        "currently unavailable",
        "quota",
        "rate limit",
        "insufficient_quota",
        "RESOURCE_EXHAUSTED",
        "429",
    ]
    lowered = answer.lower()
    return any(marker.lower() in lowered for marker in markers)


def build_extractive_fallback(retrieved: list[RetrievalResult], web_context: str | None = None) -> str:
    if retrieved:
        evidence_lines = []
        for result in retrieved[:3]:
            chunk = result.chunk
            snippet = chunk.text[:500].strip()
            if len(chunk.text) > 500:
                snippet += "..."
            evidence_lines.append(f"- {snippet} ({chunk.source}, page {chunk.page})")
        return (
            "The LLM provider is currently unavailable or quota-limited, so I cannot synthesize a full answer. "
            "Here is the most relevant grounded evidence retrieved from the uploaded PDFs:\n\n"
            + "\n".join(evidence_lines)
        )

    if web_context:
        return (
            "The LLM provider is currently unavailable or quota-limited, and no matching PDF evidence was found. "
            "External web fallback evidence was found, but it should be reviewed manually:\n\n"
            f"{web_context[:1200]}"
        )

    return "The LLM provider is currently unavailable or quota-limited, and no relevant evidence was found."


def call_llm(prompt: str) -> str:
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    try:
        if provider == "openai" and os.getenv("OPENAI_API_KEY"):
            return call_openai(prompt)
        if os.getenv("GEMINI_API_KEY"):
            return call_gemini(prompt)
    except Exception as exc:
        return f"LLM provider is currently unavailable or quota-limited: {exc}"
    return "No LLM API key is configured. Add GEMINI_API_KEY or OPENAI_API_KEY to .env, then ask again."


def call_gemini(prompt: str) -> str:
    from google import genai
    from google.genai import errors

    api_keys = get_gemini_api_keys()
    model_names = ["gemini-2.5-flash", "gemini-2.0-flash"]
    last_error = "No Gemini model was called."

    for key_index, api_key in enumerate(api_keys, start=1):
        client = genai.Client(api_key=api_key)
        for model_name in model_names:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                return (response.text or "").strip() or "The model returned an empty response."
            except errors.APIError as exc:
                last_error = f"Gemini key {key_index}, {model_name}: {exc}"

    return f"Gemini is currently unavailable. Last error: {last_error}"


def get_gemini_api_keys() -> list[str]:
    keys = [
        key.strip()
        for key in os.getenv("GEMINI_API_KEYS", "").split(",")
        if key.strip()
    ]
    single_key = os.getenv("GEMINI_API_KEY", "").strip()
    if single_key and single_key not in keys:
        keys.append(single_key)
    if not keys:
        raise ValueError("No Gemini API key is configured.")
    return keys


def call_openai(prompt: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return response.choices[0].message.content or "The model returned an empty response."

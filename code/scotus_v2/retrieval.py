"""Shared RAG utilities — FAISS, BM25, cross-encoder reranking."""

from __future__ import annotations

import hashlib
import logging
import time

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder

from scotus_v2 import config, models

log = logging.getLogger(__name__)

_cross_encoder: CrossEncoder | None = None


def _get_cross_encoder() -> CrossEncoder:
    global _cross_encoder
    if _cross_encoder is None:
        cfg = config.load()["retrieval"]
        _cross_encoder = CrossEncoder(cfg["cross_encoder"], device="cpu")
    return _cross_encoder


# Cache of finished indexes, keyed by the exact text of the documents.
# hybrid_retrieve() is called many times per case with the same documents
# (case setup plus every justice's precedent research); without the cache each
# call re-embedded the whole case with the OpenAI embeddings API. The index
# built from identical documents is the same, so results are unchanged.
_faiss_cache: dict[str, FAISS] = {}

# Embedding tokens sent to the API by this process (documents + queries),
# so runners can report embedding cost alongside model cost.
EMBED_TOKENS = {"tokens": 0, "exact": True}
_enc = None


def _count_tokens(texts: list[str]) -> int:
    global _enc
    try:
        if _enc is None:
            import tiktoken
            _enc = tiktoken.get_encoding("cl100k_base")  # tokenizer of text-embedding-3-*
        return sum(len(_enc.encode(t, disallowed_special=())) for t in texts)
    except Exception:
        EMBED_TOKENS["exact"] = False
        return sum(len(t) for t in texts) // 4


class _CountingEmbeddings(Embeddings):
    """Wraps the embedding model and counts the tokens it sends."""

    def __init__(self, inner: Embeddings):
        self.inner = inner

    def embed_documents(self, texts):
        out = self.inner.embed_documents(texts)
        EMBED_TOKENS["tokens"] += _count_tokens(list(texts))
        return out

    def embed_query(self, text):
        out = self.inner.embed_query(text)
        EMBED_TOKENS["tokens"] += _count_tokens([text])
        return out


def _docs_key(docs: list[Document]) -> str:
    h = hashlib.sha256()
    for d in docs:
        h.update(d.page_content.encode("utf-8", "ignore"))
        h.update(b"\x00")
    return h.hexdigest()


def build_faiss_index(
    docs: list[Document],
    batch_size: int = 30,
) -> FAISS | None:
    """Build (or reuse) a FAISS vector store for these documents."""
    if not docs:
        return None
    key = _docs_key(docs)
    cached = _faiss_cache.get(key)
    if cached is not None:
        return cached
    store, complete = _build_faiss_index_uncached(docs, batch_size)
    if store is not None and complete:
        _faiss_cache[key] = store
    return store


def _build_faiss_index_uncached(
    docs: list[Document],
    batch_size: int = 30,
) -> tuple[FAISS | None, bool]:
    """Build a FAISS vector store with batched embedding and retry logic.

    Returns (store, complete); complete is False if any batch failed, in which
    case the store is not cached.
    """
    complete = True
    embedding_model = _CountingEmbeddings(models.get_embedding_model())
    vector_store: FAISS | None = None

    for i in range(0, len(docs), batch_size):
        batch = docs[i : i + batch_size]
        for attempt in range(1, 4):
            try:
                if vector_store is None:
                    vector_store = FAISS.from_documents(batch, embedding_model)
                else:
                    vector_store.add_documents(batch)
                break
            except Exception as e:
                err = str(e).lower()
                if "rate" in err or "429" in err:
                    wait = min(30 * attempt, 90)
                    log.warning("Rate limit hit, waiting %ds …", wait)
                    time.sleep(wait)
                elif attempt == 3:
                    log.error("FAISS batch failed after 3 retries: %s", e)
                    complete = False
                    break
                else:
                    time.sleep(5)
        else:
            complete = False  # all attempts used up (e.g. repeated rate limits)
        time.sleep(0.5)

    return vector_store, complete


def hybrid_retrieve(
    docs: list[Document],
    query: str,
    top_k: int = 10,
) -> list[Document]:
    """Retrieve relevant documents via BM25 + FAISS, deduplicated."""
    bm25 = BM25Retriever.from_documents(docs)
    bm25.k = top_k

    bm25_docs = bm25.invoke(query)

    faiss_store = build_faiss_index(docs)
    if faiss_store:
        faiss_docs = faiss_store.as_retriever(search_kwargs={"k": top_k}).invoke(query)
    else:
        faiss_docs = []

    # Deduplicate
    seen: set[str] = set()
    unique: list[Document] = []
    for doc in bm25_docs + faiss_docs:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            unique.append(doc)
            if len(unique) >= top_k:
                break

    return unique


def rerank(
    docs: list[Document],
    query: str,
    top_n: int | None = None,
) -> list[Document]:
    """Rerank documents with the cross-encoder model."""
    if not docs:
        return []

    top_n = top_n or config.load()["retrieval"]["top_n_reranked"]
    encoder = _get_cross_encoder()

    pairs = [[query, doc.page_content] for doc in docs]
    scores = encoder.predict(pairs)

    scored = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:top_n]]


def retrieve_and_rerank(
    typed_retrievers: dict[str, object],
    queries: list[str],
    top_k_per_type: int | None = None,
    top_n_reranked: int | None = None,
    rerank_query: str = "",
) -> list[Document]:
    """Full retrieval pipeline: multi-query + multi-type + dedup + rerank."""
    cfg = config.load()["retrieval"]
    top_k_per_type = top_k_per_type or cfg["top_k_per_type"]
    top_n_reranked = top_n_reranked or cfg["top_n_reranked"]

    all_docs: list[Document] = []
    for query in queries:
        for doc_type, retriever in typed_retrievers.items():
            if not retriever:
                continue
            try:
                results = retriever.invoke(query)
                for doc in results:
                    doc.metadata["retrieved_doc_type"] = doc_type
                all_docs.extend(results)
            except Exception as e:
                log.warning("Retrieval error for %s: %s", doc_type, e)

    # Deduplicate
    seen: set[str] = set()
    unique: list[Document] = []
    for doc in all_docs:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            unique.append(doc)

    if not unique:
        return []

    return rerank(unique, rerank_query or queries[0], top_n_reranked)

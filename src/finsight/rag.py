import re
import time

from fastembed import SparseTextEmbedding, TextEmbedding
from openai import OpenAI
from pydantic import BaseModel
from qdrant_client.models import SparseVector

from finsight.config import AppConfig, load_config
from finsight.retrieval.qdrant_store import QdrantStore
from finsight.retrieval.reranker import Reranker


class RAGResult(BaseModel):
    question: str
    answer: str
    retrieved_chunks: list[dict]
    retrieve_ms: float
    llm_ms: float


def extract_query_filters(question: str) -> tuple[str | None, int | None]:
    company: str | None = None
    fiscal_year: int | None = None
    COMPANY_ALIASES = {
        "3m": "3M",
        "aes": "AES",
        "amcor": "AMCOR",
        "amd": "AMD",
        "advanced micro devices": "AMD",
        "american express": "AMERICANEXPRESS",
        "amex": "AMERICANEXPRESS",
        "best buy": "BESTBUY",
        "boeing": "BOEING",
        "cvs": "CVSHEALTH",
        "pepsico": "PEPSICO",
        "pepsi": "PEPSICO",
        "ulta": "ULTABEAUTY",
    }
    for alias, code in COMPANY_ALIASES.items():
        if alias in question.lower():
            company = code
            break
    years = re.findall(r"(20\d{2})", question)
    fiscal_year = max(map(int, years)) if years else None
    return company, fiscal_year


class NaiveRAG:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.embedder = TextEmbedding(model_name=self.cfg.retrieval.embedding_model)
        self.store = QdrantStore(
            url=self.cfg.retrieval.qdrant_url,
            collection_name=self.cfg.retrieval.collection_name,
        )
        self.client = OpenAI(base_url=cfg.llm.base_url, api_key=cfg.llm.api_key)
        if cfg.retrieval.use_hybrid:
            self.sparse_embedder = SparseTextEmbedding(
                model_name=cfg.retrieval.sparse_model
            )
        if cfg.retrieval.use_reranker:
            self.reranker = Reranker(model_name=cfg.retrieval.reranker_model)

    def retrieve(self, question: str) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        dense_vec = next(self.embedder.embed([question])).tolist()

        if not self.cfg.retrieval.use_hybrid:
            hits = self.store.search(
                query_vector=dense_vec, top_k=self.cfg.retrieval.top_k
            )
            retrieve_ms = (time.perf_counter() - t0) * 1000
            return hits, retrieve_ms

        company, fiscal_year = (
            extract_query_filters(question)
            if self.cfg.retrieval.use_metadata_filter
            else (None, None)
        )

        sv = next(self.sparse_embedder.embed([question]))
        sparse_vec = SparseVector(
            indices=sv.indices.tolist(), values=sv.values.tolist()
        )

        fetch_k = (
            self.cfg.retrieval.prefetch_k
            if self.cfg.retrieval.use_reranker
            else self.cfg.retrieval.top_k
        )
        hits = self.store.hybrid_search(
            dense_vector=dense_vec,
            sparse_vector=sparse_vec,
            top_k=fetch_k,
            company=company,
            fiscal_year=fiscal_year,
        )
        if not hits and fiscal_year is not None:
            hits = self.store.hybrid_search(
                dense_vector=dense_vec,
                sparse_vector=sparse_vec,
                top_k=fetch_k,
                company=company,
                fiscal_year=None,
            )
        if self.cfg.retrieval.use_reranker:
            hits = self.reranker.rerank(question, hits, top_k=self.cfg.retrieval.top_k)
        retrieve_ms = (time.perf_counter() - t0) * 1000
        return hits, retrieve_ms

    def _build_context(self, chunks: list[dict]) -> str:
        parts = []
        for i, chunk in enumerate(chunks, start=1):
            doc_name = chunk.get("doc_name", "unknown")
            page = chunk.get("page", "?")
            text = chunk.get("text", "")
            parts.append(f"[Source {i} | Doc: {doc_name} | Page: {page}]\n{text}")
        return "\n\n".join(parts)

    def generate(self, question: str, chunks: list[dict]) -> tuple[str, float]:
        t0 = time.perf_counter()
        SYSTEM_PROMPT = (
            "You are a financial analyst. Answer the question concisely in 1-3 sentences "
            "using ONLY the provided context from SEC filings. "
            "State the direct answer first, then cite the document name and page number. "
            "Do not summarize irrelevant sources. "
            "If the context does not contain enough information, state 'Insufficient evidence'."
        )
        context = self._build_context(chunks=chunks)
        user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n/no_think"
        resp = self.client.chat.completions.create(
            model=self.cfg.llm.model,
            temperature=self.cfg.llm.temperature,
            max_tokens=self.cfg.llm.max_tokens,
            reasoning_effort="none",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        answer = (resp.choices[0].message.content or "").strip()
        if "</think>" in answer:
            answer = answer.split("</think>")[-1].strip()
        llm_ms = (time.perf_counter() - t0) * 1000
        return answer, llm_ms

    def query(self, question: str) -> RAGResult:
        hits, retrieve_ms = self.retrieve(question=question)
        answer, llm_ms = self.generate(question=question, chunks=hits)
        valid_result = RAGResult.model_validate(
            {
                "question": question,
                "answer": answer,
                "retrieved_chunks": hits,
                "retrieve_ms": retrieve_ms,
                "llm_ms": llm_ms,
            }
        )
        return valid_result


if __name__ == "__main__":
    cfg = load_config()
    rag = NaiveRAG(cfg)
    result = rag.query("Does 3M maintain a stable trend of dividend distribution?")
    print("Answer:\n", result.answer)
    print(f"\nLatency: retrieve={result.retrieve_ms:.1f}ms | llm={result.llm_ms:.1f}ms")
    for i, c in enumerate(result.retrieved_chunks, 1):
        print(f"  #{i} {c['doc_name']} (p.{c['page']}) | score={c['score']:.3f}")

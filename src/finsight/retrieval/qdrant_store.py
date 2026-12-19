import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchValue,
    Modifier,
    PointStruct,
    Prefetch,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from finsight.ingestion.chunker import Chunk


class QdrantStore:
    def __init__(self, url: str, collection_name: str):
        self.client = QdrantClient(url)
        self.collection_name = collection_name

    def ensure_collection(
        self, vector_size: int = 384, recreate: bool = False, use_hybrid: bool = False
    ) -> None:
        if self.client.collection_exists(self.collection_name):
            if recreate:
                self.client.delete_collection(self.collection_name)
            else:
                return
        if use_hybrid:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": VectorParams(size=vector_size, distance=Distance.COSINE)
                },
                sparse_vectors_config={
                    "bm25": SparseVectorParams(modifier=Modifier.IDF)
                },
            )
        else:
            self.client.create_collection(
                self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

    def upsert_chunks(
        self,
        chunks: list[Chunk],
        dense_vectors: list[list[float]],
        batch_size: int = 100,
        sparse_vectors: list[SparseVector] | None = None,
    ) -> None:
        if sparse_vectors is None:
            points = [
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id)),
                    vector=dense_vec,
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "doc_name": chunk.doc_name,
                        "page": chunk.page,
                        "text": chunk.text,
                        "company": chunk.company,
                        "fiscal_year": chunk.fiscal_year,
                        "chunk_type": chunk.chunk_type,
                    },
                )
                for chunk, dense_vec in zip(chunks, dense_vectors, strict=True)
            ]
        else:
            points = [
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id)),
                    vector={"dense": dense_vec, "bm25": sparse_vec},
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "doc_name": chunk.doc_name,
                        "page": chunk.page,
                        "text": chunk.text,
                        "company": chunk.company,
                        "fiscal_year": chunk.fiscal_year,
                        "chunk_type": chunk.chunk_type,
                    },
                )
                for chunk, dense_vec, sparse_vec in zip(
                    chunks, dense_vectors, sparse_vectors, strict=True
                )
            ]

        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
                wait=True,
            )

            if i + batch_size > len(points):
                break

    def _built_filter(
        self, company: str | None = None, fiscal_year: int | None = None
    ) -> Filter | None:
        conditions: list[FieldCondition] = []
        if company:
            conditions.append(
                FieldCondition(key="company", match=MatchValue(value=company.upper()))
            )
        if fiscal_year:
            conditions.append(
                FieldCondition(key="fiscal_year", match=MatchValue(value=fiscal_year))
            )
        return Filter(must=conditions) if conditions else None

    def search(self, query_vector: list[float], top_k: int = 5) -> list[dict]:
        resp = self.client.query_points(
            collection_name=self.collection_name, query=query_vector, limit=top_k
        )
        return [
            {
                "score": p.score,
                "chunk_id": p.payload.get("chunk_id"),
                "doc_name": p.payload.get("doc_name"),
                "page": p.payload.get("page"),
                "text": p.payload.get("text"),
            }
            for p in resp.points
        ]

    def hybrid_search(
        self,
        dense_vector: list[float],
        sparse_vector: SparseVector,
        top_k: int = 20,
        company: str | None = None,
        fiscal_year: int | None = None,
    ) -> list[dict]:
        query_filter = self._built_filter(company, fiscal_year)
        resp = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                Prefetch(
                    query=dense_vector, using="dense", limit=top_k, filter=query_filter
                ),
                Prefetch(
                    query=sparse_vector, using="bm25", limit=top_k, filter=query_filter
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=top_k,
        )
        return [
            {
                "score": p.score,
                "chunk_id": p.payload.get("chunk_id"),
                "doc_name": p.payload.get("doc_name"),
                "page": p.payload.get("page"),
                "text": p.payload.get("text"),
                "company": p.payload.get("company"),
                "fiscal_year": p.payload.get("fiscal_year"),
                "chunk_type": p.payload.get("chunk_type"),
            }
            for p in resp.points
        ]

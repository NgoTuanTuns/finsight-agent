import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from finsight.ingestion.chunker import Chunk


class QdrantStore:
    def __init__(self, url: str, collection_name: str):
        self.client = QdrantClient(url)
        self.collection_name = collection_name

    def ensure_collection(self, vector_size: int = 384, recreate: bool = False) -> None:
        if self.client.collection_exists(self.collection_name):
            if recreate:
                self.client.delete_collection(self.collection_name)
            else:
                return
        self.client.create_collection(
            self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    def upsert_chunks(
        self, chunks: list[Chunk], vectors: list[list[float]], batch_size: int = 100
    ) -> None:
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id)),
                vector=vector,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_name": chunk.doc_name,
                    "page": chunk.page,
                    "text": chunk.text,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
                wait=True,
            )

            if i + batch_size > len(points):
                break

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

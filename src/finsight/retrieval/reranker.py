from fastembed.rerank.cross_encoder import TextCrossEncoder


class Reranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        self.model = TextCrossEncoder(model_name=model_name)

    def rerank(self, query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
        if not chunks:
            return []

        docs = [c["text"] for c in chunks]
        scores = list(self.model.rerank(query, docs))
        chunks_with_rerank_score = [
            {**chunk, "rerank_score": float(score)}
            for chunk, score in zip(chunks, scores)
        ]
        chunks_with_rerank_score.sort(key=lambda c: c["rerank_score"], reverse=True)
        return chunks_with_rerank_score[:top_k]

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client.models import SparseVector
from tqdm import tqdm

from finsight.config import load_config
from finsight.ingestion.chunker import FixedSizeChunker, TableAwareChunker
from finsight.ingestion.parser import parse_pdf_directory
from finsight.retrieval.qdrant_store import QdrantStore


def run_indexing(
    config_path: str = "configs/hybrid_rerank.yaml", recreate: bool = True
):
    cfg = load_config(config_path)
    docs = parse_pdf_directory(cfg.paths.raw_pdfs, parser=cfg.ingestion.parser)
    if cfg.ingestion.chunker == "table_aware":
        chunker = TableAwareChunker(
            cfg.ingestion.chunk_size, cfg.ingestion.chunk_overlap
        )
    else:
        chunker = FixedSizeChunker(
            cfg.ingestion.chunk_size, cfg.ingestion.chunk_overlap
        )
    chunks = chunker.chunk_pages(docs)
    text_embed = TextEmbedding(model_name=cfg.retrieval.embedding_model)
    texts = [chunk.text for chunk in chunks]
    dense_vectors = [
        vec.tolist()
        for vec in tqdm(
            text_embed.embed(texts, batch_size=64),
            total=len(texts),
            desc="Embedding",
        )
    ]
    sparse_vectors = None
    if cfg.retrieval.use_hybrid:
        sparse_embedder = SparseTextEmbedding(model_name=cfg.retrieval.sparse_model)
        sparse_vectors = [
            SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist())
            for sv in tqdm(
                sparse_embedder.embed(texts, batch_size=64),
                total=len(texts),
                desc="BM25",
            )
        ]
    Qdrantstore = QdrantStore(cfg.retrieval.qdrant_url, cfg.retrieval.collection_name)
    Qdrantstore.ensure_collection(
        vector_size=len(dense_vectors[0]),
        recreate=recreate,
        use_hybrid=cfg.retrieval.use_hybrid,
    )
    Qdrantstore.upsert_chunks(
        chunks, dense_vectors=dense_vectors, sparse_vectors=sparse_vectors
    )


if __name__ == "__main__":
    run_indexing()

from fastembed import TextEmbedding
from tqdm import tqdm

from finsight.config import load_config
from finsight.ingestion.chunker import FixedSizeChunker
from finsight.ingestion.parser import parse_pdf_directory
from finsight.retrieval.qdrant_store import QdrantStore


def run_indexing(config_path: str = "configs/naive_rag.yaml", recreate: bool = True):
    cfg = load_config(config_path)
    docs = parse_pdf_directory(cfg.paths.raw_pdfs)
    chunker = FixedSizeChunker(cfg.ingestion.chunk_size, cfg.ingestion.chunk_overlap)
    chunks = chunker.chunk_pages(docs)
    text_embed = TextEmbedding(model_name=cfg.retrieval.embedding_model)
    texts = [chunk.text for chunk in chunks]
    vectors = [
        vec.tolist()
        for vec in tqdm(
            text_embed.embed(texts, batch_size=64),
            total=len(texts),
            desc="Embedding",
        )
    ]
    Qdrantstore = QdrantStore(cfg.retrieval.qdrant_url, cfg.retrieval.collection_name)
    Qdrantstore.ensure_collection(vector_size=len(vectors[0]), recreate=recreate)
    Qdrantstore.upsert_chunks(chunks, vectors)


if __name__ == "__main__":
    run_indexing()

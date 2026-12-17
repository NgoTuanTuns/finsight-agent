from pydantic import BaseModel, Field

from finsight.ingestion.parser import PageDocument


class Chunk(BaseModel):
    chunk_id: str
    doc_name: str
    page: int = Field(default=0)
    text: str
    company: str = ""
    fiscal_year: int = 0
    chunk_type: str = "text"


class FixedSizeChunker:
    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 50):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_page(self, page_doc: PageDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        words = page_doc.text.split(" ")
        if not words:
            return []
        step = self.chunk_size - self.chunk_overlap
        for chunk_idx, start in enumerate(range(0, len(words), step)):
            window = " ".join(words[start : start + self.chunk_size])
            valid_chunk = Chunk.model_validate(
                {
                    "chunk_id": f"{page_doc.doc_name}_p{page_doc.page}_c{chunk_idx}",
                    "doc_name": page_doc.doc_name,
                    "page": page_doc.page,
                    "text": window,
                }
            )
            chunks.append(valid_chunk)
            if start + self.chunk_size >= len(words):
                break
        return chunks

    def chunk_pages(self, page_docs: list[PageDocument]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in page_docs:
            chunks.extend(self.chunk_page(page))
        return chunks


class TableAwareChunker:
    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 50):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_table(self, page_doc: PageDocument) -> list[Chunk]:
        chunk_of_tables: list[Chunk] = []
        for chunk_idx, table in enumerate(page_doc.tables):
            header = "\n".join(page_doc.text.splitlines()[:3]).strip()
            window = f"{header}\n{table}" if header else table
            valid_model = Chunk.model_validate(
                {
                    "chunk_id": f"{page_doc.doc_name}_p{page_doc.page}_t{chunk_idx}",
                    "doc_name": page_doc.doc_name,
                    "page": page_doc.page,
                    "text": window,
                    "company": page_doc.company,
                    "fiscal_year": page_doc.fiscal_year,
                    "chunk_type": "table",
                }
            )
            chunk_of_tables.append(valid_model)
        return chunk_of_tables

    def chunk_page(self, page_doc: PageDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        words = page_doc.text.split(" ")
        if words:
            step = self.chunk_size - self.chunk_overlap
            for chunk_idx, start in enumerate(range(0, len(words), step)):
                window = " ".join(words[start : start + self.chunk_size])
                valid_chunk = Chunk.model_validate(
                    {
                        "chunk_id": f"{page_doc.doc_name}_p{page_doc.page}_c{chunk_idx}",
                        "doc_name": page_doc.doc_name,
                        "page": page_doc.page,
                        "text": window,
                        "company": page_doc.company,
                        "fiscal_year": page_doc.fiscal_year,
                        "chunk_type": "text",
                    }
                )
                chunks.append(valid_chunk)
                if start + self.chunk_size >= len(words):
                    break
            chunks.extend(self.chunk_table(page_doc))
        return chunks

    def chunk_pages(self, page_docs: list[PageDocument]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in page_docs:
            chunks.extend(self.chunk_page(page))
        return chunks

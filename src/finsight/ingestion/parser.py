from pathlib import Path
from typing import Any

import pymupdf
from pydantic import BaseModel, Field, field_validator


class PageDocument(BaseModel):
    doc_name: str
    page:int = Field(default=0)
    text: str

    @field_validator('doc_name', mode='before')
    @classmethod
    def doc_name_validator(cls, n: Any) -> Any:
        if not isinstance(n, str):
            return ""
        return n.strip()

def parse_pdf_pymupdf(pdf_path: str | Path) -> list[PageDocument]:
    doc: list[PageDocument] = []
    with pymupdf.open(pdf_path) as pdf:
        for page_idx, page in enumerate(pdf):
            text = page.get_text('text').strip()
            if text:
                valid_text = PageDocument.model_validate({
                    "doc_name":Path(pdf_path).stem,
                    "page":page_idx,
                    "text":text}
                )
                doc.append(valid_text)
    return doc

def parse_pdf_directory(raw_pdf_dir: str | Path) -> list[PageDocument]:
    doc: list[PageDocument] = []
    for f in sorted(Path(raw_pdf_dir).glob('*.pdf')):
        doc.extend(parse_pdf_pymupdf(f))
    return doc


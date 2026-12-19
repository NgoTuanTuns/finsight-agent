import re
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf
from pydantic import BaseModel, Field, field_validator


class PageDocument(BaseModel):
    doc_name: str
    page: int = Field(default=0)
    text: str
    company: str = ""
    fiscal_year: int = 0
    tables: list[str] = Field(default_factory=list)

    @field_validator("doc_name", mode="before")
    @classmethod
    def doc_name_validator(cls, n: Any) -> Any:
        if not isinstance(n, str):
            return ""
        return n.strip()


def parse_doc_metadata(doc_name: str) -> tuple[str, int]:
    company = doc_name.split("_")[0].upper()
    fiscal_year = re.search(r"(20\d{2})", doc_name)
    return company, int(fiscal_year.group()) if fiscal_year else 0


def _table_to_markdown(raw_table: list[list[str | None]]) -> str:
    cleaned_table: list[list[str | None]] = []
    for row in raw_table:
        cleaned_row = [(cell or "").replace("\n", " ").strip() for cell in row]
        if any(cleaned_row):
            cleaned_table.append(cleaned_row)

    if len(cleaned_table) < 2:
        return ""

    header = "| " + " | ".join(cleaned_table[0]) + " |"
    separator = "| " + " | ".join(["---"] * len(cleaned_table[0])) + " |"
    body = ["| " + " | ".join(row) + " |" for row in cleaned_table[1:]]
    return "\n".join([header, separator, *body])


def parse_pdf_pdfplumber(pdf_path: str | Path) -> list[PageDocument]:
    doc: list[PageDocument] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_idx, page in enumerate(pdf.pages):
            raw_tables = page.extract_tables() or []
            cleaned_tables = [
                md for raw_table in raw_tables if (md := _table_to_markdown(raw_table))
            ]
            text = (page.extract_text() or "").strip()
            doc_name = Path(pdf_path).stem
            company, fiscal_year = parse_doc_metadata(doc_name)
            if text or cleaned_tables:
                valid_model = PageDocument.model_validate(
                    {
                        "doc_name": doc_name,
                        "page": page_idx,
                        "text": text,
                        "company": company,
                        "fiscal_year": fiscal_year,
                        "tables": cleaned_tables,
                    }
                )
                doc.append(valid_model)
    return doc


def parse_pdf_pymupdf(pdf_path: str | Path) -> list[PageDocument]:
    doc: list[PageDocument] = []
    with pymupdf.open(pdf_path) as pdf:
        for page_idx, page in enumerate(pdf):
            text = page.get_text("text").strip()
            if text:
                valid_text = PageDocument.model_validate(
                    {"doc_name": Path(pdf_path).stem, "page": page_idx, "text": text}
                )
                doc.append(valid_text)
    return doc


def parse_pdf_directory(
    raw_pdf_dir: str | Path, parser: str = "pymupdf"
) -> list[PageDocument]:
    doc: list[PageDocument] = []
    if parser == "pymupdf":
        parse = parse_pdf_pymupdf
    else:
        parse = parse_pdf_pdfplumber
    for f in sorted(Path(raw_pdf_dir).glob("*.pdf")):
        doc.extend(parse(f))
    return doc

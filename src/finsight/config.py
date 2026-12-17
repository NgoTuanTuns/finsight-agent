from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class PathsConfig(BaseModel):
    raw_pdfs: str
    eval: str


class IngestionConfig(BaseModel):
    parser: str
    chunker: str = "fixed"
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)

    @model_validator(mode="after")
    def check_overlap(self) -> "IngestionConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class RetrievalConfig(BaseModel):
    qdrant_url: str
    collection_name: str
    embedding_model: str
    sparse_model: str | None = None
    use_hybrid: bool = False
    use_metadata_filter: bool = False
    prefetch_k: int = Field(default=20, gt=0)
    use_reranker: bool = False
    reranker_model: str | None = None
    top_k: int = Field(gt=0)


class LLMConfig(BaseModel):
    base_url: str
    model: str
    temperature: float = Field(ge=0.0, le=2.0)
    api_key: str
    max_tokens: int = Field(gt=0)


class AppConfig(BaseModel):
    experiment_name: str
    paths: PathsConfig
    ingestion: IngestionConfig
    retrieval: RetrievalConfig
    llm: LLMConfig


def load_config(config_path: str | Path = "configs/naive_rag.yaml") -> AppConfig:
    with open(config_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
        return AppConfig.model_validate(data)

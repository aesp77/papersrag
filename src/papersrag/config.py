"""Two kinds of configuration, kept apart on purpose.

* ``Settings``   runtime knobs (paths, model names, URLs). Read from env vars
  prefixed ``PAPERSRAG_`` or a ``.env`` file. Changing them never invalidates
  the index.
* ``IndexConfig`` everything that changes the stored vectors (chunking and
  embedding). It lives in a versioned TOML file under ``configs/index/`` and
  determines the Qdrant collection name, so two configs can never share a
  collection. This is what makes eval runs comparable over time.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class ChunkConfig(BaseModel):
    chunk_size: int = 1500
    chunk_overlap: int = 200
    prepend_title: bool = True


class EmbedConfig(BaseModel):
    model: str = "qwen3-embedding:0.6b"
    query_instruction: str = (
        "Given a question about research papers and articles, retrieve passages that answer it"
    )
    sparse_model: str = "Qdrant/bm25"  # "" disables hybrid search


class IndexConfig(BaseModel):
    version: str
    chunk: ChunkConfig = ChunkConfig()
    embed: EmbedConfig = EmbedConfig()

    @property
    def fingerprint(self) -> str:
        payload = self.model_dump(exclude={"version"})
        raw = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()[:8]

    @property
    def collection_name(self) -> str:
        return f"papers_{self.version}_{self.fingerprint}"

    @property
    def hybrid(self) -> bool:
        return bool(self.embed.sparse_model)


def load_index_config(path: str | Path) -> IndexConfig:
    with open(path, "rb") as f:
        return IndexConfig.model_validate(tomllib.load(f))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PAPERSRAG_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    index_config_path: Path = Path("configs/index/v1.toml")

    # Models. Any init_chat_model string works ("ollama:gemma4:26b", "anthropic:...").
    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "ollama:gemma4:26b"
    judge_model: str = ""  # defaults to chat_model
    reranker_model: str = "BAAI/bge-reranker-base"  # fastembed cross-encoder; "" disables

    # Qdrant: embedded (file) by default; set qdrant_url for the Docker server.
    qdrant_url: str = ""

    # Retrieval
    k: int = 6  # passages given to the LLM
    fetch_k: int = 30  # candidates before reranking

    # arXiv scanning
    arxiv_categories: list[str] = ["cs.CL", "cs.LG", "cs.IR", "q-fin.CP", "q-fin.ST"]
    arxiv_max_results: int = 200

    @property
    def catalog_path(self) -> Path:
        return self.data_dir / "catalog.sqlite"

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def parsed_dir(self) -> Path:
        return self.data_dir / "parsed"

    @property
    def evals_dir(self) -> Path:
        return self.data_dir / "evals"

    @property
    def digests_dir(self) -> Path:
        return self.data_dir / "digests"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    def index_config(self) -> IndexConfig:
        return load_index_config(self.index_config_path)

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.raw_dir, self.parsed_dir, self.evals_dir,
                  self.digests_dir, self.exports_dir):
            d.mkdir(parents=True, exist_ok=True)

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class KerPaths:
    """Filesystem layout for the KER MVP layer."""

    data_root: Path = PROJECT_ROOT / "documents" / "ker"
    local_kb_dir: Path = PROJECT_ROOT / "documents" / "ker" / "local_student_kb"
    global_kb_dir: Path = PROJECT_ROOT / "documents" / "ker" / "global_reference_kb"
    mock_recsys_dir: Path = PROJECT_ROOT / "documents" / "ker" / "mock_recsys"
    eval_queries_path: Path = PROJECT_ROOT / "documents" / "ker" / "eval_queries.csv"
    user_test_events_path: Path = PROJECT_ROOT / "documents" / "ker" / "user_test_events.csv"
    eval_results_path: Path = PROJECT_ROOT / "documents" / "ker" / "eval_results.json"
    empty_pdf_dir: Path = PROJECT_ROOT / "documents" / "ker" / "_empty_pdf"
    chroma_root: Path = PROJECT_ROOT / "chroma_db_ker"
    local_chroma_dir: Path = PROJECT_ROOT / "chroma_db_ker" / "local_student_kb"
    global_chroma_dir: Path = PROJECT_ROOT / "chroma_db_ker" / "global_reference_kb"


@dataclass(frozen=True)
class KerScoringConfig:
    """Ranking and trigger defaults for the KER MVP."""

    vector_weight: float = 0.60
    keyword_weight: float = 0.30
    collaborative_weight: float = 0.10
    local_vector_weight: float = 0.70
    local_keyword_weight: float = 0.30
    coverage_threshold: float = 0.55
    top_k: int = 3
    candidate_k: int = 12


@dataclass(frozen=True)
class KerIndexConfig:
    """Indexing defaults chosen for small Markdown MVP documents."""

    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 6
    hybrid_sparse_k: int = 10
    retriever_mode: str = "hybrid"


@dataclass(frozen=True)
class KerConfig:
    paths: KerPaths = KerPaths()
    scoring: KerScoringConfig = KerScoringConfig()
    indexing: KerIndexConfig = KerIndexConfig()


LOCAL_KB_NAME = "local_student_kb"
GLOBAL_KB_NAME = "global_reference_kb"

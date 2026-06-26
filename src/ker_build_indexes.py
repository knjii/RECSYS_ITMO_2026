from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from embeddings import get_embeddings_model
from ker_chroma import Chroma
from ker_config import GLOBAL_KB_NAME, LOCAL_KB_NAME, KerConfig
from settings import Settings
from utils import get_logger


logger = get_logger("ker_build_indexes")


def _settings_for_kb(config: KerConfig, kb_name: str) -> Settings:
    settings = Settings()
    settings.pdf_dir = config.paths.empty_pdf_dir
    settings.chunk_size = config.indexing.chunk_size
    settings.chunk_overlap = config.indexing.chunk_overlap
    settings.top_k = config.indexing.top_k
    settings.hybrid_sparse_k = config.indexing.hybrid_sparse_k
    settings.retriever_mode = config.indexing.retriever_mode
    settings.neo4j_enabled = False
    settings.graph_rag_enabled = False
    settings.graph_retriever_enabled = False
    settings.graph_write_enabled = False

    if kb_name == LOCAL_KB_NAME:
        settings.markdown_dir = config.paths.local_kb_dir
        settings.chroma_dir = config.paths.local_chroma_dir
    elif kb_name == GLOBAL_KB_NAME:
        settings.markdown_dir = config.paths.global_kb_dir
        settings.chroma_dir = config.paths.global_chroma_dir
    else:
        raise ValueError(f"Unknown KB name: {kb_name}")

    settings.ingest_checkpoint_file = Path(settings.chroma_dir) / "ingest_checkpoint.json"
    return settings


def _load_markdown_documents(markdown_dir: Path, settings: Settings) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=int(settings.chunk_size),
        chunk_overlap=int(settings.chunk_overlap),
    )
    docs: list[Document] = []
    for source_path in sorted(Path(markdown_dir).rglob("*")):
        if source_path.suffix.lower() not in {".md", ".txt"}:
            continue
        raw_docs = TextLoader(str(source_path), encoding="utf-8").load()
        chunks = splitter.split_documents(raw_docs)
        for idx, doc in enumerate(chunks):
            doc.metadata["source"] = str(source_path)
            doc.metadata["chunk_id"] = f"{source_path.stem}:{idx}"
            docs.append(doc)
    return docs


def _persist_documents(docs: list[Document], settings: Settings, *, force: bool) -> None:
    chroma_dir = Path(settings.chroma_dir)
    if force and chroma_dir.exists():
        shutil.rmtree(chroma_dir, ignore_errors=True)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    store = Chroma(
        persist_directory=str(chroma_dir),
        embedding_function=get_embeddings_model(settings),
    )
    batch_size = max(1, int(settings.chroma_add_batch_size))
    for start in range(0, len(docs), batch_size):
        store.add_documents(docs[start : start + batch_size])
    if hasattr(store, "persist"):
        store.persist()


def build_ker_indexes(config: KerConfig, *, force: bool = False, kb: str = "all") -> list[Path]:
    targets: list[str]
    if kb == "all":
        targets = [LOCAL_KB_NAME, GLOBAL_KB_NAME]
    elif kb in {LOCAL_KB_NAME, GLOBAL_KB_NAME}:
        targets = [kb]
    else:
        raise ValueError(f"Unsupported --kb value: {kb}")

    built: list[Path] = []
    for kb_name in targets:
        settings = _settings_for_kb(config, kb_name)
        logger.info(
            "Building KER index: kb=%s markdown_dir=%s chroma_dir=%s",
            kb_name,
            settings.markdown_dir,
            settings.chroma_dir,
        )
        docs = _load_markdown_documents(Path(settings.markdown_dir), settings)
        if not docs:
            raise RuntimeError(f"No Markdown/TXT documents found in {settings.markdown_dir}")
        _persist_documents(docs, settings, force=force)
        built.append(Path(settings.chroma_dir))
    return built


def main() -> None:
    parser = argparse.ArgumentParser(description="Build separate Chroma indexes for KER MVP KBs.")
    parser.add_argument("--force", action="store_true", help="Recreate target KER indexes.")
    parser.add_argument(
        "--kb",
        choices=["all", LOCAL_KB_NAME, GLOBAL_KB_NAME],
        default="all",
        help="Which KER knowledge base to index.",
    )
    args = parser.parse_args()

    load_dotenv()
    built = build_ker_indexes(KerConfig(), force=bool(args.force), kb=str(args.kb))
    logger.info("KER indexes built: %s", [str(path) for path in built])


if __name__ == "__main__":
    main()

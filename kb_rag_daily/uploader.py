from __future__ import annotations

import logging
import os
import shutil
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")

import chromadb
from chromadb.config import Settings

warnings.simplefilter("ignore", FutureWarning)
import google.generativeai as genai


def init_chroma_collection(chroma_db_dir: str) -> chromadb.Collection:
    db_path = Path(chroma_db_dir)

    def get_collection() -> chromadb.Collection:
        client = chromadb.PersistentClient(
            path=str(db_path),
            settings=Settings(anonymized_telemetry=False),
        )
        return client.get_or_create_collection(
            name="optisigns_kb",
            metadata={"hnsw:space": "cosine"},
        )

    try:
        collection = get_collection()
    except KeyError as exc:
        if str(exc) != "'_type'":
            raise
        logging.warning("Chroma DB schema is incompatible; resetting generated DB at %s", db_path)
        shutil.rmtree(db_path, ignore_errors=True)
        collection = get_collection()

    logging.info("Initialized Chroma collection: optisigns_kb at %s", chroma_db_dir)
    return collection


def parse_frontmatter(content: str, file_path: Path) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "source": file_path.name,
        "path": str(file_path.as_posix()),
    }
    lines = content.splitlines()
    if lines and lines[0] == "---":
        for line in lines[1:]:
            if line == "---":
                break
            if ":" in line:
                key, value = line.split(":", 1)
                metadata[key.strip()] = value.strip().strip('"\'')
    return metadata


def embed_text(text: str, model: str, task_type: str) -> list[float]:
    response = genai.embed_content(
        model=model,
        content=text,
        task_type=task_type,
    )
    embedding = response.get("embedding") if isinstance(response, dict) else getattr(response, "embedding", None)
    if not embedding:
        raise RuntimeError("Gemini embedding response did not include an embedding vector.")
    return embedding


def embed_and_store_files(
    collection: chromadb.Collection,
    files: list[Path],
    embedding_model: str,
    sleep_seconds: float,
    skip_existing: bool,
    total_chunks: int,
) -> dict[str, Any]:
    if not files:
        logging.info("No changed Markdown chunks to upload.")
        collection_count = collection.count()
        return {
            "uploaded": 0,
            "uploaded_files_total": collection_count,
            "uploaded_files_this_run": 0,
            "uploaded_chunks_this_run": 0,
            "embedded_chunks_this_run": 0,
            "embedded_chunks_total": collection_count,
            "total_chunks": total_chunks,
            "collection_name": "optisigns_kb",
            "collection_count": collection_count,
            "embedding_model": embedding_model,
        }

    embedded_count = 0
    skipped_existing = 0

    for file_path in files:
        doc_id = file_path.stem
        if skip_existing and collection.get(ids=[doc_id])["ids"]:
            skipped_existing += 1
            logging.info("Skipping already indexed chunk: %s", file_path.name)
            continue

        content = file_path.read_text(encoding="utf-8")
        metadata = parse_frontmatter(content, file_path)
        embedding = embed_text(content, model=embedding_model, task_type="retrieval_document")
        collection.upsert(
            documents=[content],
            metadatas=[metadata],
            embeddings=[embedding],
            ids=[doc_id],
        )
        embedded_count += 1
        logging.info("Embedded chunk: %s", file_path.name)
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    collection_count = collection.count()
    return {
        "uploaded": embedded_count,
        "uploaded_files_total": collection_count,
        "uploaded_files_this_run": embedded_count,
        "uploaded_chunks_this_run": embedded_count,
        "embedded_chunks_this_run": embedded_count,
        "embedded_chunks_total": collection_count,
        "total_chunks": total_chunks,
        "skipped_existing_chunks": skipped_existing,
        "collection_name": "optisigns_kb",
        "collection_count": collection_count,
        "embedding_model": embedding_model,
    }


def retrieve_context(
    collection: chromadb.Collection,
    query: str,
    embedding_model: str,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    query_embedding = embed_text(query, model=embedding_model, task_type="retrieval_query")
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    docs = []
    if results and results["documents"] and len(results["documents"]) > 0:
        for index, doc in enumerate(results["documents"][0]):
            metadata = results["metadatas"][0][index] if results["metadatas"] else {}
            distance = results["distances"][0][index] if results["distances"] else 0
            docs.append(
                {
                    "content": doc,
                    "metadata": metadata,
                    "distance": distance,
                }
            )

    return docs


def maybe_upload_to_gemini(changed_files: list[Path], args: Any) -> dict[str, Any]:
    if args.skip_upload:
        logging.info("Skipping embedding because --skip-upload was set.")
        return {"uploaded": 0}

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        logging.warning("GEMINI_API_KEY is missing; scrape completed but embedding was skipped.")
        return {"uploaded": 0, "warning": "GEMINI_API_KEY missing"}

    genai.configure(api_key=api_key)
    logging.info("Configured Gemini API")

    collection = init_chroma_collection(args.chroma_db_dir)
    all_chunk_files = sorted((args.data_dir / "chunks").glob("*.md"))
    files_to_embed = changed_files
    collection_count = collection.count()

    if args.force_reindex or collection_count == 0:
        files_to_embed = all_chunk_files
        logging.info(
            "Reindexing all chunks because force_reindex=%s collection_count=%s",
            args.force_reindex,
            collection_count,
        )

    return embed_and_store_files(
        collection=collection,
        files=files_to_embed,
        embedding_model=args.embedding_model,
        sleep_seconds=args.embedding_sleep_seconds,
        skip_existing=collection_count == 0 and not args.force_reindex,
        total_chunks=len(all_chunk_files),
    )

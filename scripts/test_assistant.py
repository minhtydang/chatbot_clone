from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import chromadb

warnings.simplefilter("ignore", FutureWarning)
import google.generativeai as genai
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kb_rag_daily.config import SYSTEM_PROMPT, normalize_embedding_model, normalize_generation_model
from kb_rag_daily.uploader import embed_text


QUESTION = "How do I add a YouTube video?"


def main() -> int:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    chroma_db_dir = os.getenv("CHROMA_DB_DIR", "data/chroma_db")
    embedding_model = normalize_embedding_model(os.getenv("GEMINI_EMBEDDING_MODEL"))
    generation_model = normalize_generation_model(os.getenv("GEMINI_GENERATION_MODEL"))

    if not api_key:
        raise SystemExit("GEMINI_API_KEY is required.")

    genai.configure(api_key=api_key)

    client = chromadb.PersistentClient(path=chroma_db_dir)
    try:
        collection = client.get_collection(name="optisigns_kb")
    except Exception as exc:
        raise SystemExit(f"Could not find Chroma collection 'optisigns_kb': {exc}")

    query_embedding = embed_text(QUESTION, model=embedding_model, task_type="retrieval_query")
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
    )

    context_docs = []
    if results and results["documents"] and len(results["documents"]) > 0:
        for index, doc in enumerate(results["documents"][0]):
            metadata = results["metadatas"][0][index] if results["metadatas"] else {}
            article_url = metadata.get("url", "N/A")
            context_docs.append(f"Document {index + 1} (Article URL: {article_url}):\n{doc}\n")

    if not context_docs:
        print(f"No relevant documents found for: {QUESTION}")
        return 1

    context = "\n---\n".join(context_docs)
    prompt = (
        f"{SYSTEM_PROMPT}\n"
        "Use only the context documents below. If the context is insufficient, say so briefly.\n\n"
        "Formatting rule for this test: answer with exactly 4 flat bullets. "
        "Each bullet must start with '- ' at the beginning of the line. "
        "Do not indent any line and do not create sub-bullets. "
        "Put Name, URL, YouTube Shorts, and Caption details in one bullet if needed.\n\n"
        "Context documents:\n"
        f"{context}\n\n"
        f"User question: {QUESTION}"
    )

    model = genai.GenerativeModel(generation_model)
    response = model.generate_content(prompt)

    print(response.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

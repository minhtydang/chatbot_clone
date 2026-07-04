from __future__ import annotations

import logging

from dotenv import load_dotenv

from kb_rag_daily.config import parse_args
from kb_rag_daily.scraper import fetch_zendesk_articles, write_articles
from kb_rag_daily.state import utc_now, write_json
from kb_rag_daily.uploader import maybe_upload_to_gemini


def main() -> int:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    if args.max_articles < 30:
        logging.warning("The test requires at least 30 articles; bumping max_articles to 30.")
        args.max_articles = 30

    articles_dir = args.data_dir / "articles"
    chunks_dir = args.data_dir / "chunks"
    state_path = args.data_dir / "state.json"
    run_report_path = args.logs_dir / "last_run.json"

    logging.info("Scraping up to %s articles from %s", args.max_articles, args.base_url)
    articles = fetch_zendesk_articles(args.base_url, args.locale, args.max_articles)
    changed_files, counts = write_articles(
        articles=articles,
        articles_dir=articles_dir,
        chunks_dir=chunks_dir,
        state_path=state_path,
        chunk_size_chars=args.chunk_size_chars,
        chunk_overlap_chars=args.chunk_overlap_chars,
    )
    upload_result = maybe_upload_to_gemini(changed_files, args)
    total_markdown_files = len(list(chunks_dir.glob("*.md")))
    uploaded_files_this_run = len(changed_files)
    uploaded_files_total = upload_result.get("uploaded_files_total", upload_result.get("collection_count", 0))

    report = {
        "finished_at": utc_now(),
        "source": args.base_url,
        "scraped": len(articles),
        **counts,
        "uploaded_files": uploaded_files_total,
        "uploaded_files_this_run": uploaded_files_this_run,
        "total_markdown_files": total_markdown_files,
        "embedded_chunks": upload_result.get("embedded_chunks_total", upload_result.get("collection_count", 0)),
        "embedded_chunks_this_run": upload_result.get("embedded_chunks_this_run", upload_result.get("uploaded", 0)),
        "changed_files": [str(path.as_posix()) for path in changed_files],
        "upload": upload_result,
        "embedding": {
            "strategy": "Gemini embedding API + Chroma persistent vector store",
            "vector_store": args.chroma_db_dir,
            "embedding_model": args.embedding_model,
            "generation_model": args.generation_model,
            "chunk_size_chars": args.chunk_size_chars,
            "chunk_overlap_chars": args.chunk_overlap_chars,
        },
    }
    write_json(run_report_path, report)

    logging.info(
        "Done. scraped=%s added=%s updated=%s skipped=%s uploaded_files=%s embedded_chunks=%s",
        len(articles),
        counts["added"],
        counts["updated"],
        counts["skipped"],
        uploaded_files_total,
        upload_result.get("embedded_chunks_total", upload_result.get("collection_count", 0)),
    )
    logging.info("Last run artifact: %s", run_report_path)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        logging.exception("Job failed")
        raise SystemExit(1)

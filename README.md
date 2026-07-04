# kb-rag-daily

Daily OptiBot mini-clone job. It scrapes OptiSigns Help Center articles, converts them to clean Markdown chunks, embeds them with the Gemini API into a local Chroma vector store, and answers questions with cited Article URLs.

## Structure

```text
kb_rag_daily/
  config.py    # CLI/env config and assistant prompt
  scraper.py   # Zendesk fetch, HTML cleanup, Markdown output
  state.py     # hashes, JSON state, timestamps
  uploader.py  # Gemini embeddings, Chroma upsert, retrieval helpers
main.py        # one-shot daily job entrypoint
data/          # generated article JSON, Markdown chunks, Chroma DB, state
logs/          # last_run.json
screenshots/   # assistant answer screenshot
```

## Setup

```bash
cp .env.sample .env
pip install -r requirements.txt
```

Fill `.env` with `GEMINI_API_KEY`. Get it from https://aistudio.google.com/app/apikey.

## Run locally

```bash
python main.py
```

For scraper-only testing:

```bash
python main.py --skip-upload
```

## Docker

```bash
docker build -t kb-rag-daily .
docker run --env-file .env kb-rag-daily
```

The container runs once, logs `added`, `updated`, `skipped`, upload counts, writes `logs/last_run.json`, and exits.

## Daily job

Deploy as a Docker cron job on Render/Railway/Fly/DigitalOcean. Schedule: `0 2 * * *`. Add cloud env vars from `.env`.

Logs: TODO add deployed job log URL.

## Assistant test

Ask in terminal:

```bash
python scripts/test_assistant.py
```

Screenshot: `screenshots/assistant-youtube-answer.png`

## RAG Pipeline

- **Embedding**: Gemini Embedding API (`models/gemini-embedding-001` by default)
- **Vector Store**: Local persistent Chroma DB at `data/chroma_db`
- **LLM**: Gemini generation model (`models/gemini-2.5-flash` by default)
- **Retrieval**: Top 3 documents per query
- **Chunking**: Markdown chunks around 6000 chars with 600 char overlap; every chunk keeps `Article URL`
- **Rate limiting**: `EMBEDDING_SLEEP_SECONDS=2` slows embedding calls and the job resumes by skipping already indexed chunks
- **Prompt**: Required OptiBot system prompt plus retrieved context

Verified locally:

- `python main.py`: scraped `30` articles and indexed `44` Markdown chunks.
- `logs/last_run.json`: Chroma collection count `44`.
- `python scripts/test_assistant.py`: answers "How do I add a YouTube video?" with cited Article URL.

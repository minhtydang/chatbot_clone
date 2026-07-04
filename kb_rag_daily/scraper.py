from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from ftfy import fix_text
from markdownify import markdownify as html_to_markdown
from slugify import slugify

from kb_rag_daily.state import content_hash, load_json, utc_now, write_json


@dataclass(frozen=True)
class Article:
    article_id: str
    title: str
    url: str
    html: str
    updated_at: str


def requests_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "Accept": "application/json,text/html;q=0.9,*/*;q=0.8",
            "User-Agent": "kb-rag-daily/1.0 (+take-home-test)",
        }
    )
    return session


def fetch_zendesk_articles(base_url: str, locale: str, max_articles: int) -> list[Article]:
    session = requests_session()
    urls = [
        f"{base_url.rstrip('/')}/api/v2/help_center/{locale}/articles.json",
        f"{base_url.rstrip('/')}/api/v2/help_center/articles.json",
    ]

    last_error: Exception | None = None
    for start_url in urls:
        articles: list[Article] = []
        next_url: str | None = f"{start_url}?per_page=100&sort_by=updated_at&sort_order=desc"
        logging.info("Trying Zendesk API: %s", start_url)

        while next_url and len(articles) < max_articles:
            try:
                response = session.get(next_url, timeout=30)
                response.raise_for_status()
                payload = response.json()
            except Exception as exc:
                last_error = exc
                logging.warning("Zendesk API attempt failed: %s", exc)
                break

            for item in payload.get("articles", []):
                if item.get("draft"):
                    continue

                html = item.get("body") or ""
                title = item.get("title") or f"article-{item.get('id')}"
                article_url = item.get("html_url") or item.get("url") or ""
                if not html or not article_url:
                    continue

                articles.append(
                    Article(
                        article_id=str(item.get("id", article_url)),
                        title=title.strip(),
                        url=article_url,
                        html=html,
                        updated_at=item.get("updated_at") or item.get("created_at") or "",
                    )
                )
                if len(articles) >= max_articles:
                    break

            next_url = payload.get("next_page")

        if articles:
            return articles[:max_articles]

    raise RuntimeError(f"Could not fetch articles from Zendesk API: {last_error}")


def absolutize_links(soup: BeautifulSoup, article_url: str) -> None:
    for tag in soup.find_all(["a", "img"]):
        attr = "href" if tag.name == "a" else "src"
        value = tag.get(attr)
        if value and not value.startswith(("mailto:", "tel:", "#")):
            tag[attr] = urljoin(article_url, value)


def remove_noise(soup: BeautifulSoup) -> None:
    selectors = [
        "nav",
        "footer",
        "header",
        "aside",
        "script",
        "style",
        ".article-votes",
        ".article-more-questions",
        ".article-relatives",
        ".related-articles",
        ".recent-articles",
        ".breadcrumbs",
        ".search",
    ]
    for selector in selectors:
        for node in soup.select(selector):
            node.decompose()


def markdown_for_article(article: Article) -> str:
    soup = BeautifulSoup(article.html, "html.parser")
    remove_noise(soup)
    absolutize_links(soup, article.url)
    title = fix_text(article.title).strip()

    body = html_to_markdown(
        str(soup),
        heading_style="ATX",
        bullets="-",
        strip=["script", "style"],
    )
    body = fix_text(body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()

    if not body.startswith("#"):
        body = f"# {title}\n\n{body}"

    return (
        "---\n"
        f'title: "{title.replace(chr(34), chr(39))}"\n'
        f"url: {article.url}\n"
        f"article_id: {article.article_id}\n"
        f"updated_at: {article.updated_at}\n"
        "---\n\n"
        f"{body}\n\n"
        f"Article URL: {article.url}\n"
    )


def chunk_markdown(markdown: str, max_chars: int, overlap_chars: int) -> list[str]:
    if len(markdown) <= max_chars:
        return [markdown]

    paragraphs = re.split(r"\n{2,}", markdown)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        next_len = current_len + len(paragraph) + 2
        if current and next_len > max_chars:
            chunk = "\n\n".join(current).strip()
            chunks.append(chunk)
            overlap = chunk[-overlap_chars:] if overlap_chars > 0 else ""
            current = [overlap, paragraph] if overlap else [paragraph]
            current_len = sum(len(item) + 2 for item in current)
        else:
            current.append(paragraph)
            current_len = next_len

    if current:
        chunks.append("\n\n".join(current).strip())

    return chunks


def write_chunk_files(
    markdown: str,
    chunk_dir: Path,
    slug: str,
    article: Article,
    max_chars: int,
    overlap_chars: int,
) -> list[Path]:
    chunks = chunk_markdown(markdown, max_chars=max_chars, overlap_chars=overlap_chars)
    chunk_paths: list[Path] = []

    for stale_path in chunk_dir.glob(f"{slug}--chunk-*.md"):
        stale_path.unlink()

    for index, chunk in enumerate(chunks, start=1):
        chunk_path = chunk_dir / f"{slug}--chunk-{index:03d}.md"
        chunk_text = (
            "---\n"
            f'title: "{fix_text(article.title).strip().replace(chr(34), chr(39))}"\n'
            f"url: {article.url}\n"
            f"article_id: {article.article_id}\n"
            f"updated_at: {article.updated_at}\n"
            f"chunk_index: {index}\n"
            f"chunk_count: {len(chunks)}\n"
            "---\n\n"
            f"{chunk}\n\n"
            f"Article URL: {article.url}\n"
        )
        chunk_path.write_text(chunk_text, encoding="utf-8")
        chunk_paths.append(chunk_path)

    return chunk_paths


def write_articles(
    articles: list[Article],
    articles_dir: Path,
    chunks_dir: Path,
    state_path: Path,
    chunk_size_chars: int = 6000,
    chunk_overlap_chars: int = 600,
) -> tuple[list[Path], dict[str, int]]:
    articles_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    state = load_json(state_path, {"articles": {}})
    previous_articles = state.setdefault("articles", {})

    changed_files: list[Path] = []
    counts = {"added": 0, "updated": 0, "skipped": 0}

    for article in articles:
        slug = slugify(article.title, max_length=80) or slugify(article.article_id)
        raw_path = articles_dir / f"{slug}.json"
        markdown = markdown_for_article(article)
        chunk_paths = write_chunk_files(
            markdown=markdown,
            chunk_dir=chunks_dir,
            slug=slug,
            article=article,
            max_chars=chunk_size_chars,
            overlap_chars=chunk_overlap_chars,
        )
        digest = content_hash(markdown)
        key = article.url
        old = previous_articles.get(key)

        raw_payload = {
            "article_id": article.article_id,
            "title": article.title,
            "url": article.url,
            "updated_at": article.updated_at,
            "html": article.html,
        }
        raw_path.write_text(json.dumps(raw_payload, indent=2), encoding="utf-8")

        if old is None:
            counts["added"] += 1
            changed_files.extend(chunk_paths)
        elif old.get("hash") != digest:
            counts["updated"] += 1
            changed_files.extend(chunk_paths)
        else:
            counts["skipped"] += 1

        previous_articles[key] = {
            "article_id": article.article_id,
            "title": article.title,
            "chunks": [str(path.as_posix()) for path in chunk_paths],
            "hash": digest,
            "updated_at": article.updated_at,
            "last_seen_at": utc_now(),
        }

    state["last_run_at"] = utc_now()
    write_json(state_path, state)
    return changed_files, counts

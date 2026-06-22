"""News ingestion: free RSS by default, normalized to items."""
from __future__ import annotations

DEFAULT_FEEDS = [
    "https://feeds.reuters.com/reuters/topNews",
    "https://feeds.bbci.co.uk/news/world/rss.xml",
]


def fetch_news(feeds: list[str] | None, limit: int = 10) -> list[str]:
    feeds = feeds or DEFAULT_FEEDS
    items: list[str] = []
    try:
        import feedparser
    except ImportError:
        return items
    for url in feeds:
        try:
            parsed = feedparser.parse(url)
            for e in parsed.entries[:limit]:
                title = getattr(e, "title", "")
                if title:
                    items.append(title)
        except Exception:  # noqa: BLE001
            continue
    return items[:limit]

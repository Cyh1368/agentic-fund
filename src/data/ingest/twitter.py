"""Twitter feed via twitterapi.io. Auth + cursoring handled here.

Endpoints (verified against https://docs.twitterapi.io):
  - GET https://api.twitterapi.io/twitter/tweet/advanced_search
        params: query, queryType=Latest|Top, cursor
  - GET https://api.twitterapi.io/twitter/user/last_tweets
        params: userName|userId, cursor
Both authenticate with the `X-API-Key` header, page ~20 posts at a time, and
return {tweets:[...], has_next_page, next_cursor}.

COST: twitterapi.io bills PER POST RETURNED (~$0.00015/read), not per call. A
search returning 20 posts is 20 reads. We therefore:
  - hard-cap max_results at 100 and default to 25,
  - count every returned post in a session cost meter,
  - log the running cost on every call,
  - expose get_data_cost_report() for reads + estimated USD this session.

Public API (module-level, backed by a session-singleton client):
  search_tweets(query, max_results=25, since_hours=None) -> list[Tweet]
  get_user_tweets(handle, max_results=25)                -> list[Tweet]
  get_data_cost_report()                                 -> dict
"""
from __future__ import annotations

import logging
import os
import time

import requests

from ...core.schemas import Tweet

log = logging.getLogger("twitterapi")

BASE_URL = "https://api.twitterapi.io"
SEARCH_PATH = "/twitter/tweet/advanced_search"
USER_TWEETS_PATH = "/twitter/user/last_tweets"

PAGE_SIZE = 20                 # posts per page (twitterapi.io fixed)
MAX_RESULTS_CAP = 100          # hard cap — reject anything larger
DEFAULT_MAX_RESULTS = 25
USD_PER_READ = 0.00015         # billed per post returned
MAX_QPS = 3                    # twitterapi.io limit: 3 requests/second
TWEET_MAX_CHARS = 400          # truncate body before it hits the LLM (token cost)
RETRY_429 = 3                  # retries on rate-limit before giving up
BACKOFF_BASE_S = 1.0           # exponential backoff base on 429


class TwitterClient:
    def __init__(self, api_key: str | None = None, base_url: str = BASE_URL,
                 max_qps: float = MAX_QPS):
        self.api_key = api_key or os.environ.get("TWITTERAPI_IO_KEY")
        self.base_url = base_url
        self._min_interval = 1.0 / max_qps if max_qps > 0 else 0.0
        self._last_request_ts = 0.0
        # session cost meter
        self.reads = 0
        self.calls = 0
        self.estimated_cost_usd = 0.0

    # ---- rate limiting ----
    def _get(self, url: str, params: dict, headers: dict):
        """GET with client-side throttle (<=MAX_QPS) and 429 backoff."""
        for attempt in range(RETRY_429 + 1):
            wait = self._min_interval - (time.monotonic() - self._last_request_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_request_ts = time.monotonic()
            resp = requests.get(url, params=params, headers=headers, timeout=20)
            if getattr(resp, "status_code", 200) == 429 and attempt < RETRY_429:
                backoff = BACKOFF_BASE_S * (2 ** attempt)
                log.warning("twitterapi.io 429 rate-limited; backoff %.1fs (attempt %d/%d)",
                            backoff, attempt + 1, RETRY_429)
                time.sleep(backoff)
                continue
            resp.raise_for_status()
            return resp
        resp.raise_for_status()
        return resp

    # ---- cost meter ----
    def _record_reads(self, n: int, context: str) -> None:
        self.reads += n
        self.calls += 1
        self.estimated_cost_usd = round(self.reads * USD_PER_READ, 6)
        log.info("twitterapi.io %s: +%d reads | session reads=%d calls=%d est=$%.5f",
                 context, n, self.reads, self.calls, self.estimated_cost_usd)

    def cost_report(self) -> dict:
        return {
            "reads": self.reads,
            "calls": self.calls,
            "estimated_cost_usd": self.estimated_cost_usd,
            "usd_per_read": USD_PER_READ,
        }

    # ---- low-level paged fetch ----
    def _paged(self, path: str, params: dict, max_results: int, context: str) -> list[dict]:
        """Fetch pages until we have max_results posts or run out of pages.
        Counts every returned post toward the cost meter."""
        if not self.api_key:
            raise RuntimeError("TWITTERAPI_IO_KEY is not set; cannot call twitterapi.io")
        headers = {"X-API-Key": self.api_key}
        collected: list[dict] = []
        cursor = ""
        # Only fetch as many pages as we actually need (cost discipline).
        while len(collected) < max_results:
            q = dict(params, cursor=cursor)
            resp = self._get(self.base_url + path, q, headers)
            body = resp.json()
            # tweets live at the top level, or nested under `data` on some routes.
            tweets = body.get("tweets")
            if tweets is None and isinstance(body.get("data"), dict):
                tweets = body["data"].get("tweets")
            tweets = tweets or []
            self._record_reads(len(tweets), context)
            collected.extend(tweets)
            if not body.get("has_next_page") or not body.get("next_cursor"):
                break
            cursor = body["next_cursor"]
        return collected[:max_results]

    # ---- public methods ----
    def search_tweets(self, query: str, max_results: int = DEFAULT_MAX_RESULTS,
                      since_hours: int | None = None) -> list[Tweet]:
        max_results = _check_cap(max_results)
        q = query
        if since_hours is not None and "since_time:" not in q:
            since_epoch = int(time.time() - since_hours * 3600)
            q = f"{q} since_time:{since_epoch}"
        raw = self._paged(SEARCH_PATH,
                          {"query": q, "queryType": "Latest"},
                          max_results, context=f"search({query!r})")
        return [_normalize(t) for t in raw]

    def get_user_tweets(self, handle: str, max_results: int = DEFAULT_MAX_RESULTS) -> list[Tweet]:
        max_results = _check_cap(max_results)
        raw = self._paged(USER_TWEETS_PATH,
                          {"userName": handle.lstrip("@")},
                          max_results, context=f"user(@{handle.lstrip('@')})")
        return [_normalize(t) for t in raw]


def _check_cap(max_results: int) -> int:
    if max_results > MAX_RESULTS_CAP:
        raise ValueError(
            f"max_results={max_results} exceeds hard cap {MAX_RESULTS_CAP}; "
            "twitterapi.io bills per post returned — request fewer.")
    if max_results <= 0:
        raise ValueError("max_results must be positive")
    return max_results


def _truncate(text: str, limit: int = TWEET_MAX_CHARS) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def _normalize(t: dict) -> Tweet:
    author = t.get("author") or {}
    return Tweet(
        id=str(t.get("id", "")),
        text=_truncate(t.get("text", "")),
        url=t.get("url"),
        created_at=t.get("createdAt"),
        author=author.get("userName"),
        author_name=author.get("name"),
        retweet_count=int(t.get("retweetCount") or 0),
        reply_count=int(t.get("replyCount") or 0),
        like_count=int(t.get("likeCount") or 0),
        view_count=int(t.get("viewCount") or 0),
        lang=t.get("lang"),
    )


# ---- session singleton + module-level API ----
_client: TwitterClient | None = None


def get_client() -> TwitterClient:
    global _client
    if _client is None:
        _client = TwitterClient()
    return _client


def search_tweets(query: str, max_results: int = DEFAULT_MAX_RESULTS,
                  since_hours: int | None = None) -> list[Tweet]:
    return get_client().search_tweets(query, max_results, since_hours)


def get_user_tweets(handle: str, max_results: int = DEFAULT_MAX_RESULTS) -> list[Tweet]:
    return get_client().get_user_tweets(handle, max_results)


def get_data_cost_report() -> dict:
    return get_client().cost_report()

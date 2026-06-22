"""Load and validate all configuration/env. Refuses to start if invalid.

Safety rule: live trading requires MODE=live AND LIVE_TRADING_CONFIRMED=true
AND at least one venue with mode: live. Otherwise we fall back to paper.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"

# Keys we must never print in any summary/log.
SECRET_ENV_KEYS = {
    "OPENROUTER_API_KEY",
    "ALPACA_API_SECRET_KEY",
    "ALPACA_API_KEY_ID",
    "KALSHI_API_KEY_ID",
    "POLYGON_WALLET_PRIVATE_KEY",
    "TWITTERAPI_IO_KEY",
}


def _load_yaml(name: str) -> dict:
    path = CONFIG_DIR / name
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _env(key: str, default: str | None = None) -> str | None:
    val = os.environ.get(key, default)
    if val is not None:
        val = val.strip().strip("\r")
        # Defensive: dotenv can leak an inline comment as the value when the
        # value is empty (e.g. `KEY=    # note`). No real config starts with #.
        if val.startswith("#"):
            val = default if default is not None else ""
    return val


def _env_bool(key: str, default: bool = False) -> bool:
    val = _env(key)
    if val is None:
        return default
    return val.lower() in ("1", "true", "yes", "on")


def _env_float(key: str, default: float) -> float:
    val = _env(key)
    try:
        return float(val) if val not in (None, "") else default
    except ValueError:
        return default


@dataclass
class Settings:
    openrouter_api_key: str | None
    llm_daily_budget_usd: float
    mode: str  # effective mode after validation
    requested_mode: str
    live_confirmed: bool
    db_path: str
    auto_approve_max_notional: float
    approval_timeout_min: float
    # Alpaca
    alpaca_key_id: str | None
    alpaca_secret_key: str | None
    alpaca_base_url: str
    # Kalshi
    kalshi_env: str
    kalshi_key_id: str | None
    kalshi_private_key_path: str
    # Polymarket
    polymarket_enabled: bool
    polymarket_live: bool
    polygon_wallet_key: str | None
    # Twitter (twitterapi.io)
    twitterapi_io_key: str | None
    twitter_enabled: bool = False
    twitter_max_results: int = 20
    twitter_since_hours: int = 24
    twitter_max_candidates: int = 3       # cap candidates enriched per cycle (cost)
    twitter_daily_budget_usd: float = 0.50
    # Event tracking: when to re-evaluate a market we've already seen.
    track_price_delta: float = 0.003      # re-research if price moves >= this FRACTION (0.3%)
    track_revalidate_hours: float = 6.0   # else re-research at least this often
    # News
    news_rss_feeds: list[str] = field(default_factory=list)
    # configs
    models: dict = field(default_factory=dict)
    risk: dict = field(default_factory=dict)
    venues: dict = field(default_factory=dict)
    arbitrage: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def live_venues(self) -> list[str]:
        return [
            name
            for name, v in self.venues.get("venues", {}).items()
            if v.get("mode") == "live" and v.get("enabled")
        ]

    def safe_summary(self) -> str:
        """Config summary with NO secret values."""
        def mask(v):
            return "<set>" if v else "<unset>"

        lines = [
            f"mode={self.mode} (requested={self.requested_mode})",
            f"live_confirmed={self.live_confirmed}",
            f"db_path={self.db_path}",
            f"llm_daily_budget_usd={self.llm_daily_budget_usd}",
            f"auto_approve_max_notional={self.auto_approve_max_notional}",
            f"openrouter_api_key={mask(self.openrouter_api_key)}",
            f"alpaca_key_id={mask(self.alpaca_key_id)}",
            f"alpaca_secret_key={mask(self.alpaca_secret_key)}",
            f"alpaca_base_url={self.alpaca_base_url}",
            f"kalshi_env={self.kalshi_env}",
            f"kalshi_key_id={mask(self.kalshi_key_id)}",
            f"polymarket_enabled={self.polymarket_enabled} live={self.polymarket_live}",
            f"polygon_wallet_key={mask(self.polygon_wallet_key)}",
            f"news_rss_feeds={len(self.news_rss_feeds)} configured",
            f"live_venues={self.live_venues()}",
        ]
        if self.warnings:
            lines.append("warnings=" + "; ".join(self.warnings))
        return "\n".join("  " + ln for ln in lines)


def load_settings(env_file: str | None = None, require_llm: bool = False) -> Settings:
    if load_dotenv is not None:
        load_dotenv(env_file or (ROOT / ".env"), override=bool(env_file))

    warnings: list[str] = []
    requested_mode = (_env("MODE", "paper") or "paper").lower()
    live_confirmed = _env_bool("LIVE_TRADING_CONFIRMED", False)

    models = _load_yaml("models.yaml")
    risk = _load_yaml("risk.yaml")
    venues = _load_yaml("venues.yaml")
    arbitrage = _load_yaml("arbitrage.yaml") if (CONFIG_DIR / "arbitrage.yaml").exists() else {}

    openrouter_api_key = _env("OPENROUTER_API_KEY")

    # Determine effective mode with fail-safe fallback to paper.
    mode = "paper"
    if requested_mode == "live":
        live_venue_names = [
            name
            for name, v in venues.get("venues", {}).items()
            if v.get("mode") == "live" and v.get("enabled")
        ]
        if not live_confirmed:
            warnings.append(
                "MODE=live requested but LIVE_TRADING_CONFIRMED!=true; "
                "falling back to paper."
            )
        elif not live_venue_names:
            warnings.append(
                "MODE=live requested but no venue has mode: live; "
                "falling back to paper."
            )
        else:
            mode = "live"

    db_path = _env("TRADING_DB_PATH", "./data/trading.db")

    s = Settings(
        openrouter_api_key=openrouter_api_key,
        llm_daily_budget_usd=_env_float("LLM_DAILY_BUDGET_USD", 2.0),
        mode=mode,
        requested_mode=requested_mode,
        live_confirmed=live_confirmed,
        db_path=db_path,
        auto_approve_max_notional=_env_float("AUTO_APPROVE_MAX_NOTIONAL", 10.0),
        approval_timeout_min=_env_float("APPROVAL_TIMEOUT_MIN", 10.0),
        alpaca_key_id=_env("ALPACA_API_KEY_ID"),
        alpaca_secret_key=_env("ALPACA_API_SECRET_KEY"),
        alpaca_base_url=_env("ALPACA_BASE_URL", "https://paper-api.alpaca.markets"),
        kalshi_env=(_env("KALSHI_ENV", "demo") or "demo").lower(),
        kalshi_key_id=_env("KALSHI_API_KEY_ID"),
        kalshi_private_key_path=_env("KALSHI_PRIVATE_KEY_PATH", "./secrets/kalshi_rsa.pem"),
        polymarket_enabled=_env_bool("POLYMARKET_ENABLED", False),
        polymarket_live=_env_bool("POLYMARKET_LIVE", False),
        polygon_wallet_key=_env("POLYGON_WALLET_PRIVATE_KEY"),
        twitterapi_io_key=_env("TWITTERAPI_IO_KEY"),
        twitter_enabled=_env_bool("TWITTER_ENABLED", False),
        twitter_max_results=int(_env_float("TWITTER_MAX_RESULTS", 20)),
        twitter_since_hours=int(_env_float("TWITTER_SINCE_HOURS", 24)),
        twitter_max_candidates=int(_env_float("TWITTER_MAX_CANDIDATES", 3)),
        twitter_daily_budget_usd=_env_float("TWITTER_DAILY_BUDGET_USD", 0.50),
        track_price_delta=_env_float("TRACK_PRICE_DELTA", 0.003),
        track_revalidate_hours=_env_float("TRACK_REVALIDATE_HOURS", 6.0),
        news_rss_feeds=[u.strip() for u in (_env("NEWS_RSS_FEEDS", "") or "").split(",") if u.strip()],
        models=models,
        risk=risk,
        venues=venues,
        arbitrage=arbitrage,
        warnings=warnings,
    )

    if require_llm and not s.openrouter_api_key:
        raise SystemExit("OPENROUTER_API_KEY is required to run LLM-dependent flows.")

    # Safety: prod kalshi only makes sense in live mode.
    if s.kalshi_env == "prod" and s.mode != "live":
        warnings.append("KALSHI_ENV=prod but mode!=live; kalshi adapter will use demo.")

    return s

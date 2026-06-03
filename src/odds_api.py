from __future__ import annotations

"""Secure API client for fetching bookmaker odds.

Currently implements The Odds API v4.  It fetches odds only; it never places bets.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
import json
import logging
import os
import time

import requests

from odds_normalization import utc_now_iso

LOGGER = logging.getLogger(__name__)


class OddsAPIError(RuntimeError):
    pass


class OddsAPIRateLimitError(OddsAPIError):
    pass


@dataclass(frozen=True)
class OddsAPIQuota:
    requests_remaining: str | None = None
    requests_used: str | None = None
    requests_last: str | None = None

    @classmethod
    def from_headers(cls, headers: Mapping[str, str]) -> "OddsAPIQuota":
        return cls(
            requests_remaining=headers.get("x-requests-remaining"),
            requests_used=headers.get("x-requests-used"),
            requests_last=headers.get("x-requests-last"),
        )


class TheOddsAPIClient:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_key_env: str = "ODDS_API_KEY",
        base_url: str = "https://api.the-odds-api.com/v4",
        timeout_seconds: float = 20.0,
        raw_dir: str | Path | None = "outputs/raw_odds",
        min_seconds_between_requests: float = 1.0,
    ) -> None:
        self.api_key_env = api_key_env
        self.api_key = api_key or os.getenv(api_key_env)
        if not self.api_key:
            raise OddsAPIError(f"Missing API key. Set environment variable {api_key_env}.")
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = float(timeout_seconds)
        self.raw_dir = Path(raw_dir) if raw_dir else None
        self.min_seconds_between_requests = float(min_seconds_between_requests)
        self._last_request_time = 0.0
        self.session = requests.Session()
        self.last_quota: OddsAPIQuota | None = None

    def _sleep_for_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_time
        wait = self.min_seconds_between_requests - elapsed
        if wait > 0:
            time.sleep(wait)

    def _write_raw(self, name: str, payload: Any, headers: Mapping[str, str]) -> Path | None:
        if not self.raw_dir:
            return None
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)
        path = self.raw_dir / f"{timestamp}_{safe}.json"
        out = {
            "fetched_at": utc_now_iso(),
            "quota": OddsAPIQuota.from_headers(headers).__dict__,
            "payload": payload,
        }
        path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def _get(self, path: str, params: dict[str, Any] | None = None, *, raw_name: str) -> Any:
        self._sleep_for_rate_limit()
        params = dict(params or {})
        params["apiKey"] = self.api_key
        url = f"{self.base_url}/{path.lstrip('/')}"
        response = self.session.get(url, params=params, timeout=self.timeout_seconds)
        self._last_request_time = time.monotonic()
        self.last_quota = OddsAPIQuota.from_headers(response.headers)
        if response.status_code == 429:
            raise OddsAPIRateLimitError("The Odds API rate limit was hit (HTTP 429). Increase delay or reduce markets/regions.")
        if response.status_code >= 400:
            body = response.text[:500]
            raise OddsAPIError(f"Odds API request failed with HTTP {response.status_code}: {body}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise OddsAPIError(f"Odds API returned non-JSON response: {exc}") from exc
        raw_path = self._write_raw(raw_name, payload, response.headers)
        if raw_path:
            LOGGER.info("Stored raw odds response at %s", raw_path)
        if self.last_quota:
            LOGGER.info("Odds API quota: remaining=%s used=%s last=%s", self.last_quota.requests_remaining, self.last_quota.requests_used, self.last_quota.requests_last)
        return payload

    def fetch_sports(self, *, include_all: bool = False) -> list[dict[str, Any]]:
        params: dict[str, Any] = {}
        if include_all:
            params["all"] = "true"
        return self._get("sports", params, raw_name="sports")

    def fetch_odds(
        self,
        *,
        sport_key: str,
        regions: str | None = None,
        markets: str = "h2h",
        bookmakers: str | None = None,
        odds_format: str = "decimal",
        date_format: str = "iso",
        event_ids: str | None = None,
        commence_time_from: str | None = None,
        commence_time_to: str | None = None,
        include_links: bool = False,
        include_sids: bool = False,
        include_bet_limits: bool = False,
    ) -> list[dict[str, Any]]:
        if not sport_key or sport_key.startswith("["):
            raise OddsAPIError("A concrete sport_key is required. Use fetch_sports() to discover provider sport keys.")
        params: dict[str, Any] = {
            "markets": markets,
            "oddsFormat": odds_format,
            "dateFormat": date_format,
        }
        if bookmakers:
            params["bookmakers"] = bookmakers
        elif regions:
            params["regions"] = regions
        else:
            raise OddsAPIError("Either regions or bookmakers must be provided")
        if event_ids:
            params["eventIds"] = event_ids
        if commence_time_from:
            params["commenceTimeFrom"] = commence_time_from
        if commence_time_to:
            params["commenceTimeTo"] = commence_time_to
        if include_links:
            params["includeLinks"] = "true"
        if include_sids:
            params["includeSids"] = "true"
        if include_bet_limits:
            params["includeBetLimits"] = "true"
        raw_name = f"odds_{sport_key}_{markets}_{regions or bookmakers}"
        return self._get(f"sports/{sport_key}/odds", params, raw_name=raw_name)


def load_saved_odds_payload(path: str | Path) -> list[dict[str, Any]]:
    """Load either a raw API list or the wrapper produced by _write_raw."""
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(obj, dict) and "payload" in obj:
        payload = obj["payload"]
    else:
        payload = obj
    if not isinstance(payload, list):
        raise OddsAPIError(f"Saved odds payload {path} must contain a list of events")
    return payload

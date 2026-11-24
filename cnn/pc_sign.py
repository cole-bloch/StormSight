"""One shared, thread-safe Planetary Computer access token per collection.

The planetary_computer package fetches a token per thread when its cache is empty or expired,
so many download threads hit the token service at once and get rate-limited (HTTP 429). This
keeps one token per collection behind a lock, renews it 10 minutes before it expires, and backs
off when the service says to slow down.
"""
import threading
import time
from datetime import datetime, timezone

import requests

_LOCK = threading.Lock()
_TOKENS = {}                     # collection -> (token, expiry as unix time)


def token(collection):
    with _LOCK:
        tok, exp = _TOKENS.get(collection, (None, 0))
        if tok and exp - time.time() > 600:
            return tok
        for attempt in range(10):
            r = requests.get(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}", timeout=30)
            if r.status_code == 200:
                j = r.json()
                exp = datetime.fromisoformat(j["msft:expiry"].replace("Z", "+00:00")).replace(tzinfo=timezone.utc)
                _TOKENS[collection] = (j["token"], exp.timestamp())
                return j["token"]
            time.sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError(f"could not get a Planetary Computer token for {collection}: {r.status_code}")


def sign(href, collection):
    return f"{href}?{token(collection)}"

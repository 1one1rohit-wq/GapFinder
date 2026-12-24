"""Pre-warm the deployed endpoint so demo day has no cold start.

Hits the public URL (and, if set, a report route) a few times and reports the
HTTP status + latency. Usage:

    python scripts/prewarm.py [URL]

Default URL: $GAPFINDER_URL (required if no argument given).
"""

from __future__ import annotations

import os
import sys
import time

import requests

DEFAULT_WAIT = 5
RETRIES = 3


def main() -> int:
    url = (sys.argv[1] if len(sys.argv) > 1 else "").strip() or os.getenv("GAPFINDER_URL", "").strip()
    if not url:
        print(
            "usage: python scripts/prewarm.py <URL>\n"
            "or set GAPFINDER_URL in the environment.",
            file=sys.stderr,
        )
        return 1

    ok = 0
    for attempt in range(1, RETRIES + 1):
        try:
            started = time.monotonic()
            resp = requests.get(url, timeout=120)
            latency = (time.monotonic() - started) * 1000
            status = "ok" if resp.status_code < 500 else "server error"
            print(f"attempt {attempt}: HTTP {resp.status_code} ({status}) in {latency:.0f} ms")
            if resp.status_code < 500:
                ok += 1
        except requests.RequestException as exc:
            print(f"attempt {attempt}: request failed: {exc}")
        if ok >= 2:
            print("endpoint is warm")
            return 0
        time.sleep(DEFAULT_WAIT)

    print("endpoint did not warm up after retries", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
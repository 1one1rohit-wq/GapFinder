"""Launch the reactive GapFinder UI (FastAPI + SSE + single static page).

Usage:
    python scripts/run_ui.py [--port 8000] [--host 127.0.0.1]

Set SANDBOX_MODE=local for the offline sandbox emulator, or leave it unset /
remote for the real sandbox. Open http://<host>:<port>/ in a browser.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SANDBOX_MODE", "local" if not os.getenv("NEBIUS_API_KEY") else os.getenv("SANDBOX_MODE", "remote"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    import uvicorn

    uvicorn.run("ui_server.server:app", host=args.host, port=args.port, reload=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
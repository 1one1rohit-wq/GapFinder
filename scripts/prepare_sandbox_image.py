"""Provision the reusable sandbox ML image (tag:gapfinder/ml:3.11) via contree-sdk.

Flow (per docs/platform-notes.md section 3): use the python:3.11-slim image,
pip install requirements.txt inside it (non-disposable run so the result image
persists), then tag the resulting image for reuse so audit runs start hot.

Runs on the LOCAL machine using the SDK — never inside a sandbox shell.

Requires working sandbox credentials (NEBIUS_API_KEY / NEBIUS_PROJECT_ID).
Usage: python scripts/prepare_sandbox_image.py [--tag gapfinder/ml:3.11]
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contree_sdk import ContreeSync

from agent import config

DEFAULT_TAG = "gapfinder/ml:3.11"
DEFAULT_BASE = "python:3.11-slim"
PIP_COMMAND = (
    "python -m pip install --no-cache-dir --disable-pip-version-check "
    "pandas numpy scikit-learn shap matplotlib requests && "
    "python -c \"import pandas, numpy, sklearn, shap, matplotlib; "
    "print('IMPORTS_OK', pandas.__version__, numpy.__version__, "
    "sklearn.__version__, shap.__version__, matplotlib.__version__)\""
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--tag", default=DEFAULT_TAG)
    args = parser.parse_args()

    key = os.getenv("NEBIUS_API_KEY")
    project = os.getenv("NEBIUS_PROJECT_ID")
    if not key or not project:
        print(
            "prepare_sandbox_image needs NEBIUS_API_KEY and NEBIUS_PROJECT_ID.\n"
            "Configure them in .env first.",
            file=sys.stderr,
        )
        return 1

    print(f"installing ML packages on {args.base} ...")
    client = ContreeSync()
    result = (
        client.images.use(args.base)
        .run("sh", args=["-c", PIP_COMMAND], timeout=1800, disposable=False)
        .wait()
    )
    print("exit_code:", result.exit_code)
    if result.exit_code != 0:
        print(f"image prep failed:\n{result.stderr[:2000]}", file=sys.stderr)
        return 1
    tail = (result.stdout or "").strip().splitlines()
    print("stdout tail:", tail[-1] if tail else "")
    new_img = result.tag_as(args.tag)
    print(f"tagged {new_img.uuid} as {args.tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
# Deployment Notes (Nebius Serverless Endpoints)

**PENDING VERIFICATION:** these are the intended steps; the exact Nebius
console fields must be checked against the official docs before the first
deploy (`https://docs.nebius.com/compute/containers/serverless`). Nothing here
is a substitute for a real smoke test on the public URL.

## What we deploy

A single Streamlit container (`Dockerfile`) running `ui/app.py`. Secrets are
passed as environment variables at deploy time — never baked into the image.

## Build and push the image

```bash
docker build -t gapfinder-ui .
docker tag gapfinder-ui <registry>/gapfinder-ui:latest
docker push <registry>/gapfinder-ui:latest
```

The image must `pip install contree-sdk` (see `requirements.txt`) — the
sandbox wrapper (`agent/sandbox.py`) drives the Contree sandbox through the
SDK, not raw REST.

## Create the Serverless Endpoint

1. Nebius console → **Containers → Serverless Endpoints** → **Create**.
2. Point the endpoint at the pushed image.
3. Set environment variables:
   - `NEBIUS_API_KEY` (inference + sandbox SDK auth)
   - `NEBIUS_PROJECT_ID` (sandbox SDK auth; confirmed project id
     `aiproject-e00fp3fz0v1xq5fqjv`)
   - `SANDBOX_IMAGE=tag:gapfinder/ml:3.11`
   - `SANDBOX_MODE=remote`
   - `DEMO_MODE=0` (set to `1` only for the fallback demo)
   - (Legacy `SANDBOX_API_KEY`/`SANDBOX_BASE_URL` are no longer used by the
     SDK-based wrapper; omit them. The deployed credential must also come from
     a **beta-approved account** — beta gating was the original 403 blocker.)
4. Port: expose `8501` (Streamlit's default in the Dockerfile CMD).
5. Assign a public URL.

## Pre-warm before the demo

```bash
python scripts/prewarm.py https://<endpoint-url>
```

## Demo-mode fallback

If the live service fails on demo day, run the container (or a second
endpoint) with `DEMO_MODE=1`. The UI then serves the cached
`data/gapfinder_runs/adult_run1/` results instantly. Set
`DEMO_CACHE_DIR` to point at any run directory.

## Smoke test

- From a different device/network: upload `data/toy.csv`, run a Mode A audit,
  download `report.md`.
- Confirm `run_log.json` shows at least one `source: template` or a repair when
  `FORCE_FIRST_FAILURE=1` is set on the endpoint.
- Check the phone-width layout in a browser's device toolbar.
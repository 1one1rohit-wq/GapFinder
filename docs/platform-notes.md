# Platform Notes

Running log of real platform details discovered while building GapFinder: model IDs, sandbox behavior, permission scopes, and anything else Task 01's "verification before coding" step turns up. Update this file, don't recreate it, as more is confirmed.

Verified against the official Nebius Token Factory docs. Sources cited per section. Anything still unverified is marked **PENDING VERIFICATION**.

---

## Incident: Sandbox spawn permission (403)

**Status: RESOLVED** (2026-10-03). Root cause was **beta access gating on the
account** — the sandbox API was only reachable once the account was approved
for the sandbox beta in the Nebius dashboard. It was **not** an IAM scope you
toggle separately on the token (the earlier "spawn/spawn_disposable scope"
hypothesis was wrong). Once beta access was approved, the same token and
project worked immediately with no token/scope changes. The `contree-sdk`
path below is confirmed working end to end.

### Error

```
403: spawn or spawn_disposable error
```

Raised when the sandbox wrapper attempts to create a sandbox instance to run generated or template scripts. Inference calls (Nemotron nano and super) succeed; only the sandbox spawn step fails.

### Root cause (corrected 2026-10-03)

**Beta access gating** on the Nebius/Token Factory account. The sandboxes
feature required the account (or project) to be approved for the beta in the
dashboard before ANY spawn call succeeds, regardless of token scopes. The
earlier hypothesis — that the API token lacked a "spawn / spawn_disposable"
IAM scope that could be toggled on the token — was incorrect; there is no such
token-level scope to enable. Once beta access was approved, the exact same
token and project began working with no changes to `.env`, the token, or any
code. No code change fixed this; it was purely an account/dashboard state.

### Scope name

~~Exact scope identifier to enable on the token, once located in the
dashboard.~~ **SUPERSEDED (2026-10-03):** no token scope exists. The blocker
was beta access gating on the account. Fill in only if a future platform
change reintroduces a scope model:

```
Scope name: ______________________________
Where enabled (dashboard path): ______________________________
Enabled by / date: ______________________________
```

Fill this in the moment the fix lands — it's the one piece of information most likely to be needed again (token rotation, teammate onboarding, Task 07 deployment).

### Fix verification steps (run in this order once the scope is enabled)

**Status: COMPLETE (2026-10-03).** All checks re-ran successfully with the
working `contree-sdk` wrapper; see the pass log below and section 2 for the
confirmed API shape.

1. Re-run the full chain:
   ```
   python scripts/hello_chain.py
   ```
   Expected output: `2.0`

2. Task 01 acceptance checklist:

   - [x] **(3a) DONE (2026-10-03).** `python scripts/hello_chain.py` prints `2.0`
   - [x] **(3b) DONE (2026-10-03).** `pandas`, `numpy`, `scikit-learn`, `shap`, `matplotlib` all import successfully inside a spawned sandbox (provisioned image `gapfinder/ml:3.11`, versions: pandas 3.0.6, numpy 2.4.6, scikit-learn 1.9.1, shap 0.51.0, matplotlib 3.11.2)
   - [x] **(3c) DONE (2026-10-03).** A deliberate exception (`raise ValueError("test")`) returns `exit_code=1` with `stderr` captured, and does not crash `agent/sandbox.py`
   - [x] **(3d) DONE.** `pytest tests/test_code_utils.py` passes (33/33, 2026-10-03)
   - [x] **(3e) DONE.** Secrets scan clean — no secrets in code, logs, or git history (no git repo present; `.env.example` holds placeholders only)

3. **Result:** the incident is closed. Record the pass (timestamp + who ran it) below — don't delete this section, since it documents a real platform constraint (beta gating) for anyone who regenerates the token later.

**Pass log:**
```
3d pytest test_code_utils.py:  PASS 33/33  (2026-10-03 / opencode)
3e secrets scan:               PASS        (2026-10-03 / opencode)
3a hello_chain.py -> 2.0:      PASS        (2026-10-03 / opencode)
3b package imports in sandbox: PASS        (2026-10-03 / opencode)  -> printed "ok"
3c broken-script stderr test:  PASS        (2026-10-03 / opencode)  -> exit_code=1, stderr captured
```

---

## Task 07 deployment flag: verify credential + SDK access on Serverless Endpoints

This 403 was caught in local/dev use of the token. Before Day 6 deployment, confirm the same gating (and now the `contree-sdk` requirement) doesn't resurface in a different form on Nebius Serverless Endpoints:

- [ ] Does the deployed endpoint use the same token/account, or does Serverless Endpoints provision its own service credentials for sandbox spawning?
- [ ] If it's a separate credential, does *that* credential come from a **beta-approved account**? Beta gating was the real blocker here — a non-beta service account would fail identically even with a valid key. Verify explicitly, don't assume.
- [ ] The deployed endpoint must also be able to run `contree-sdk` (the confirmed SDK), not just talk REST: the endpoint's Python image needs `pip install contree-sdk`, and its env vars must include `NEBIUS_API_KEY` and `NEBIUS_PROJECT_ID` so `ContreeSync()` can authenticate. This is a dependency of the `agent/sandbox.py` remote mode.
- [ ] Re-run the equivalent of `hello_chain.py` against the deployed endpoint (not just locally) before considering Task 07 done.
- [ ] If deployment uses infrastructure-as-code or an env-var-driven secret, note where the SDK install + env vars need to be set so it isn't a manual one-off that gets forgotten on redeploy.

Add this as an explicit line item to Task 07's acceptance tests when you get there — a sandbox that works locally but wasn't propagated (SDK install + env + beta-approved credential) to the deployed endpoint is a classic last-day failure. (Already added to `coding-agent-prompts/07-ui-and-deploy.md`.)

---

## 1. Inference: model IDs and base URL

Source: model catalog at https://tokenfactory.nebius.com/model-catalog.md
("the JSON endpoint `/api/public/models_info` is the authoritative
machine-readable source") and cookbook
https://github.com/nebius/token-factory-cookbook/blob/main/models/nemotron.

| Tier | Model ID (default) | In $/1M | Out $/1M | Context | Region | Confirmed working |
| --- | --- | --- | --- | --- | --- | --- |
| nano | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B` | 0.06 | 0.24 | 262K | eu-north1 | yes (2026-09-27) |
| super | `nvidia/nemotron-3-super-120b-a12b` | 0.30 | 0.90 | 256K | us-central1 | yes (2026-09-27) |
| ultra | `nvidia/Nemotron-3-Ultra-550b-a55b` | 1.00 | 3.00 | 1024K | us-central1 | not yet tested |

- API is OpenAI-compatible. `POST {base}/chat/completions`.
- Base URL: `https://api.tokenfactory.nebius.com/v1/` (north-1). Cookbook also
  shows `https://api.tokenfactory.us-central1.nebius.com/v1/` for us-central1
  models. Auth: `Authorization: Bearer $NEBIUS_API_KEY`.
- Source: https://docs.tokenfactory.nebius.com/api-reference/introduction and
  available on `/v1/models`.

## 2. Sandboxes (Contree)

Source: https://docs.tokenfactory.nebius.com/sandboxes/overview and the
Contree OpenAPI at https://eu-north.nebius.computer/static/api.yaml.

### 2.1 Confirmed API shape (the SDK you actually use)

**CONFIRMED WORKING (2026-10-03).** The sandbox is driven by the official
`contree-sdk` package — **not** a hand-rolled REST wrapper. The SDK code below
runs on the LOCAL machine; it is never pasted into a sandbox shell.

```python
from contree_sdk import ContreeSync

client = ContreeSync()                              # reads env vars
sandbox = client.images.use("python:3.12-slim")     # resolve image by tag
result = sandbox.run("python", args=["-c", code]).wait()
print(result.stdout)                                # str
print(result.exit_code)                             # int
print(result.stderr)                                # str
```

- SDK name: `contree-sdk` — `pip install contree-sdk` (pinned `==0.3.6` in
  `requirements.txt`)
- Client class: `ContreeSync` (`from contree_sdk import ContreeSync`)
- Image selection: `client.images.use("python:3.12-slim")` — pass a bare tag
  or OCI ref; the SDK re-adds the `tag:` prefix itself, so do **not** pass
  `tag:...`. (`agent/sandbox.py` strips `tag:` from `SANDBOX_IMAGE`.)
- Execution: `image.run("python", args=["-c", code], ...).wait()`; `run()`
  accepts `files` (dict container-path -> local path/bytes), `timeout`
  (seconds), `disposable` (bool). Non-zero exit does **not** raise — it is
  read from `result.exit_code`. A run exceeding `timeout` raises
  `OperationTimedOutError` (map to a timed-out result in the wrapper).
- Output: `result.stdout`, `result.stderr` (decoded `str`), `result.exit_code`
  (int). Download produced files from a non-disposable run with
  `result.read("/path")` -> bytes (or `result.download(path, local)`).
- Required env vars: `NEBIUS_API_KEY` and `NEBIUS_PROJECT_ID` (read by the
  SDK's `IAMAuth`; a `Project` header is added automatically).
- Our Project ID: **`aiproject-e00fp3fz0v1xq5fqjv`** (2026-10-03 — verified
  working; the `.env` value was corrected to this after a stale
  `tenantuseraccount-...` value was found there).
- Base URL: the SDK defaults to `https://api.tokenfactory.nebius.com/sandboxes/`;
  no `SANDBOX_BASE_URL` override needed for the SDK path.
- The sandbox image for audits is **`gapfinder/ml:3.11`** (provisioned
  2026-10-03 via `scripts/prepare_sandbox_image.py`, now SDK-based). Contains
  pandas 3.0.6, numpy 2.4.6, scikit-learn 1.9.1, shap 0.51.0,
  matplotlib 3.11.2.

### 2.2 Proof this is confirmed working

```
$ python test_sandbox.py            # isolated SDK proof (Task 1)
RESULT_STDOUT: '29\n'
RESULT_EXIT_CODE: 0
RESULT_STDERR: ''
TASK1_PASS: expected 29

$ python scripts/hello_chain.py      # LLM -> safety-check -> sandbox (Task 3a)
2.0
```

Confirmed by: opencode, 2026-10-03.

### 2.3 Original REST notes (superseded by the SDK)

The wrapper previously targeted the raw REST API (`POST /v1/instances`,
`POST /v1/files`, poll `GET /v1/operations/{id}`, download via
`GET /v1/inspect/{image_uuid}/download`). That code was wrong for the real
platform and has been replaced by `contree-sdk`. The REST notes below are kept
for reference only:

**VERIFIED LIVE (2026-09-26):** the `Project` header is mandatory. A request
to `POST /v1/instances` (or `POST /v1/files`) without it returns
`400 {"error": "Missing \"Project\" header"}`. Set `NEBIUS_PROJECT_ID` from the
Token Factory project dashboard (the API key alone does not identify the
project; no endpoint exposes it).

- REST base URL: `https://api.tokenfactory.nebius.com/sandboxes/v1` (the
  OpenAPI server template is `{baseUrl}/v1`, `baseUrl` default
  `https://api.tokenfactory.nebius.com/sandboxes`).
- Auth (per `IAMBearerAuth` + `IAMProjectHeader` schemas):
  - `Authorization: Bearer <iam-token>`
  - `Project: <project-id>` header (**required — verified live**)
- Spawn: `POST /v1/instances` with body fields `command`, `image`
  (`<uuid>` or `tag:<name>`), `shell`, `cwd`, `env`, `timeout` (s),
  `truncate_output_at` (default 1 MiB, max 10 MiB), `disposable`,
  `networking` (`.enabled`), `files` (map of container path ->
  `{"uuid", "uid", "gid", "mode"}`), `stdin`, `resources_limits`.
  Returns 201 with `uuid`; the run is an async operation.
- Upload inputs: `POST /v1/files` body = raw file content, 201 -> `{uuid,
  sha256, size}`.
- Poll: `GET /v1/operations/{operationId}` until `status` in
  {SUCCESS, FAILED, CANCELLED}; `metadata.result` is an `InstanceResult` with
  `state.exit_code`, `state.timed_out`, `stdout`/`stderr` (StreamRepr
  `{value, encoding: ascii|base64, truncated}`), `resources.elapsed_time`.
- Download produced files: `GET /v1/inspect/{image_uuid}/download?path=...`
  — requires the `result_image_uuid` of a **non-disposable** run.
- Timeouts / limits: `timeout` caps script execution; network is off by
  default? **PENDING VERIFICATION** — the API has `networking.enabled`
  (default true). The old wrapper set `networking.enabled: false`; the SDK's
  `run()` exposes no networking toggle, so safety is enforced purely by
  `code_utils.is_safe` (no-network hard rule) — confirmed pip reaches PyPI
  inside a spawned sandbox (2026-10-03).
- Memory/CPU: `resources_limits.max_layer_bytes` (writable layer), per-run
  `consumed_memory`/`consumed_cpu` reported by the tenant init.
- Cleanup: disposable instances (`disposable: true`) discard all state after
  the run — that is the documented "cleanup" mechanism and the wrapper uses
  it whenever no output files must be pulled back. Non-disposable runs must
  return files; the produced image has **no documented delete endpoint** in
  the OpenAPI (only `remove-tags-from-an-image`). The platform garbage
  collects images; we log the produced image UUID in run_log for auditing.

## 3. Python environment inside the sandbox

- Recommended public image: `python:3.11-slim` (or `python:3.12-slim`).
- The slim image does **not** ship pandas/scikit-learn/shap; packages must be
  installed (`pip install`), then the image re-tagged for reuse — this is the
  documented `prepare-environment` / `install-packages` pattern.
- We therefore provision a fixed image `gapfinder/ml:3.11` via
  `scripts/prepare_sandbox_image.py` (now SDK-based: import python:3.11-slim,
  pip install the five packages, non-disposable run, tag). Requiring `shap`
  cross-compiles heavy deps; preinstalling once keeps every audit run hot.
- **CONFIRMED (2026-10-03):** pandas, numpy, scikit-learn, shap, matplotlib
  all import inside the provisioned image. Exact versions: pandas 3.0.6,
  numpy 2.4.6, scikit-learn 1.9.1, shap 0.51.0, matplotlib 3.11.2.
  Verification script printed `ok` from inside a spawned sandbox.
- Note: the SDK's `run()` has no networking toggle, and pip reaches PyPI from
  inside a spawned sandbox (confirmed 2026-10-03). Network safety is enforced
  by `code_utils.is_safe` (no-network hard rule) at the wrapper level.

## 4. Costs and limits (work in progress)

- Nano/Super/Ultra pricing above. Planner on super, coder on nano/super,
  repair on super, reporter on super. Usage is logged per call to
  `outputs/<run_id>/usage.json` for the cost report.
- Rate limit specifics **PENDING VERIFICATION** (docs cover scaling rules).

## 5. What to check with real credentials (first integration run)

1. `NEBIUS_API_KEY` + `NEBIUS_PROJECT_ID` fill: one chat call each for
   nano/super/ultra (record latency in docs/model-notes.md). — nano/super
   confirmed live 2026-09-27; ultra pending.
2. Sandbox: hello-world run, file upload, file download back, pip install.
   — **DONE (2026-10-03)** via the `contree-sdk` path: isolated sum test,
   file upload/download round-trip, and pip install all verified.
3. Confirm all of pandas, numpy, scikit-learn, shap, matplotlib import in the
   provisioned `gapfinder/ml:3.11` image; record the exact versions.
   — **DONE (2026-10-03):** pandas 3.0.6, numpy 2.4.6, scikit-learn 1.9.1,
   shap 0.51.0, matplotlib 3.11.2.

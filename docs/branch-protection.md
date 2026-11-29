# Branch Protection Setup

The CI workflow in `.github/workflows/ci.yml` runs four jobs (`lint`, `types`,
`security`, `test`) plus an aggregating `ci-status` job. To make the pipeline
enforce quality on `main`, enable branch protection once via the GitHub UI or
the `gh` CLI.

## Option A — GitHub web UI

1. Open **Settings → Branches → Add branch protection rule**.
2. **Branch name pattern:** `main`
3. Enable:
   - Require a pull request before merging
   - Require approvals: `1`
   - Dismiss stale pull request approvals when new commits are pushed
   - Require status checks to pass before merging
   - Require branches to be up to date before merging
   - Do not allow bypassing the above settings
4. Under **Status checks that are required**, add:
   - `CI Status`
5. Click **Create** / **Save changes**.

> Only `CI Status` is required. It fans in `lint`, `types`, `security`, and
> `test`, so a single check gates the merge and the matrix legs are covered.

## Option B — GitHub CLI (`gh`)

```bash
gh api \
  --method PUT \
  -H "Accept: application/vnd.github+json" \
  /repos/kamalrajput23/Jarvis-Desktop-Voice-Assistant/branches/main/protection \
  -f required_status_checks='{"strict":true,"contexts":["CI Status"]}' \
  -f enforce_admins=false \
  -f required_pull_request_reviews='{"required_approving_review_count":1,"dismiss_stale_reviews":true}' \
  -f restrictions=null
```

## What each job guarantees

| Job | Gate |
|-----|------|
| `lint` | `ruff check` + `ruff format --check` pass |
| `types` | `mypy` reports no type errors on core modules |
| `security` | No secrets in history (gitleaks); no known CVEs in dependencies (pip-audit) |
| `test` | Offline unit suite passes on Python 3.11 and 3.12 (Windows) |
| `ci-status` | Fails if any of the above failed |

## Local parity

Run the same checks locally before pushing:

```bash
pip install -r requirements-dev.txt
ruff check .
ruff format --check .
mypy src/jarvis/main.py src/jarvis/jarvis_brain.py src/jarvis/actions.py src/jarvis/jarvis_memory.py src/jarvis/speaker_verifier.py src/jarvis/trace_logger.py src/jarvis/settings.py
pytest tests/test_offline_suite.py -v -m "not hardware"
```

> The `hardware` marker covers tests that drive the real GUI (screenshots,
> volume/media keys, window management including Alt+F4). They are skipped by
> default so a local run never steals focus or closes your editor. CI runs the
> full suite (including `hardware`) inside an isolated Windows VM.
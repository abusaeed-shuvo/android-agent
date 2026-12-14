## What does this PR do?

<!-- Brief description and motivation. Link related issues, e.g. "Fixes #12". -->

## Checklist

- [ ] Branch is based on `master` and the change is focused (one logical change)
- [ ] `uv run ruff check .` passes
- [ ] `uv run ruff format --check .` passes (or files were formatted with `uv run ruff format .`)
- [ ] `uv run pytest` run — result noted below (there are no tests yet, so "no tests collected" is expected until tests are added)
- [ ] Dry-run behaviour verified where relevant (e.g. `uv run python src/control/adb_controller.py --tap 540 1200`)
- [ ] Commit contains no screenshots, logs, `.venv/`, secrets, or machine-specific files
- [ ] `README.md` / `CHANGELOG.md` updated if user-facing behaviour or flags changed

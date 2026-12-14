# Contributing

Thanks for your interest in `android-agent`! Contributions of all sizes are
welcome — especially tests, since `tests/` is currently empty.

By participating you agree to follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Setting up the development environment

Prerequisites: [uv](https://docs.astral.sh/uv/getting-started/installation/),
Python 3.13 (uv can install it), and `adb` from Android platform-tools on your
`PATH` (see [README.md](README.md#android-setup)).

```bash
git clone https://github.com/abusaeed-shuvo/android-agent.git
cd android-agent
uv sync            # creates .venv from uv.lock, incl. dev tools
```

## Running the code

```bash
# Screenshot + device info (needs a connected device)
uv run python src/vision/screen_observer.py --info

# Controller in dry-run mode (safe, needs no device)
uv run python src/control/adb_controller.py --tap 540 1200
uv run python src/control/adb_controller.py --key HOME
```

Most controller logic can be exercised in dry-run mode, which prints the ADB
command instead of running it. If you add flags, keep dry-run as the default.

## Tests

```bash
uv run pytest
```

There are no tests yet — adding the first ones (e.g. coordinate validation,
key allow-list, dry-run output) would be a great first contribution.
Prefer tests that mock `subprocess` so they pass without a phone attached.

## Linting and formatting

```bash
uv run ruff check .
uv run ruff format --check .
```

`ruff` is the project's linter/formatter (dev dependency in `pyproject.toml`).
There is no custom ruff configuration yet, so defaults apply.

Note: on the current `master`, `ruff check .` reports a few pre-existing style
issues in `src/` (a blank line before the shebang, scripts not marked
executable, and unsorted imports in `screen_observer.py`), and
`ruff format --check .` would reformat `adb_controller.py`. These predate
the lint setup and are a good first cleanup PR — until they are fixed, the
CI lint step is non-blocking.

## Coding conventions

- Python 3.13+, standard library first; keep dependencies minimal and justified.
- Match the existing style: small single-purpose modules, `argparse` CLIs,
  `subprocess` with `check=True`, explicit `ValueError`/`RuntimeError` messages.
- Validate inputs before invoking ADB (see `_validate` in the controller).
- Dry-run must remain the default for anything that acts on a device.
- Keep functions and flags documented where they appear; ambiguous behaviour
  should raise a clear error rather than silently continuing.
- Do not commit screenshots, logs, `.venv/`, or machine-specific files —
  `.gitignore` covers these; check `git status` before committing.
- Do not commit secrets (API keys, device serials in docs/examples, etc.).

## Reporting bugs

Use the [bug report template](.github/ISSUE_TEMPLATE/bug_report.md) and include:

- your OS, Python version (`python3 --version`), and `uv --version`
- Android version and device model (without serial numbers)
- the exact command you ran and its full output
- whether it happened in dry-run or `--execute` mode

For security vulnerabilities, do **not** open a public issue — see
[SECURITY.md](SECURITY.md).

## Requesting features

Use the [feature request template](.github/ISSUE_TEMPLATE/feature_request.md).
Describe the use case and, if possible, how it fits the
[Roadmap](ROADMAP.md). Feasibility (local, low-resource, safe-by-default)
matters more than feature count.

## Pull request expectations

- One logical change per pull request; explain *what* changed and *why*.
- Branch from `master`; keep the diff focused (no unrelated reformatting).
- Run `uv run ruff check .`, `uv run ruff format --check .`, and
  `uv run pytest` before submitting, and mention the results in the PR.
- If you change CLI flags or behaviour, update `README.md` (and `CHANGELOG.md`)
  in the same PR — docs must only describe flags that exist.
- Use the [pull request template](.github/pull_request_template.md).

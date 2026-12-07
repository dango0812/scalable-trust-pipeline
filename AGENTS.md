# Agent guidelines

How to work in this repository, for coding agents and AI reviewers (Claude Code, CodeRabbit,
Copilot) as much as for people. CI enforces most of it.

## Setup and checks

- `uv sync --extra cpu` installs the locked dependencies (`--extra gpu` on a CUDA server, never
  both).
- `sh scripts/install-hooks.sh`, once per clone, points git at `.githooks/`.
- `sh scripts/check.sh` runs every gate CI runs, in the same order: `ruff check`,
  `ruff format --check`, `mypy` (strict) and `pytest --cov`, which fails under 100% line and
  branch coverage. A green run here means a green CI.

## Layout

- `src/trustpipe/`: `bronze` lands source bytes exactly as they arrived, `silver` decodes,
  canonicalizes and judges them, `gold` keeps trusted, deduplicated documents and chunks, and
  `index` searches gold chunks with their provenance. `archive` lands WARC files in bronze,
  `identity` holds content-derived identifiers and canonical source URIs, `lake` the table
  schemas, paths, atomic file IO and commit receipts, `trust` the source registry and its
  decisions, and `runtime` the parallel executor, run logs and metrics.
- `config/sources.toml` is trust policy: the SHA-256 of its canonical form is the policy id on
  every `silver.trust` row, so a rule change re-judges trust and is reviewed like code.
- `tests/` mirrors the package, one directory per layer.
- [scalable-trust-model](https://github.com/dango0812/scalable-trust-model) reads the lake
  formats with this package, so a format change also needs a change there.

## Code

- Python 3.12+, line length 100. mypy requires an error code on every `type: ignore`.
- Every change keeps line and branch coverage at 100%.
- The same input gives the same bytes on Linux and Windows and in every run: write text as
  UTF-8 with `newline="\n"`, use `pathlib`, use time-zone-aware datetimes, and never depend
  on iteration order, the clock or the machine. CI tests on both systems.

## Git and pull requests

- Never commit or push to `main`; it changes only through pull requests, which are
  squash-merged, so the pull request title becomes the commit on `main`.
- Branch names: `<type>/<kebab-case-description>`, e.g. `feat/core-schema`, `ci/github-actions`.
- Commit messages and pull request titles follow Conventional Commits: `type(scope): subject`,
  a lower-case subject without a final period, and lines of at most 100 characters. Types:
  build, chore, ci, docs, feat, fix, perf, refactor, revert, style, test.
  `scripts/commit_lint.py` checks them in the commit-msg hook and in CI.
- Pull request descriptions follow `.github/pull_request_template.md`: an Overview of what was
  wrong or missing and why it matters, then one concrete change per bullet, starting with a
  verb.
- Third-party GitHub Actions are pinned to a full commit SHA with the tag in a trailing
  comment, and event fields reach shell steps through `env`. Dependabot updates the pins.

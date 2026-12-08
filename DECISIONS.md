# Decisions

Each entry: what was chosen, why, and what was rejected.

## Benchmark design and statistics

### One shared Markdown rendering with exact character-span provenance

Every chunker receives the exact same rendered page (`tachunk/document.py`): one sentence per line, the table rendered as Markdown (header row, separator row, data rows), and blank lines between pre-table text, table, and post-table text. `compose()` records the exact `[start, end)` character span of every FinQA unit (`text_j` and `table_i`). Length-based chunkers (`fixed` and `recursive`) slice that string and derive `full` (`start <= s and e <= end`) and `part` (`s < end and start < e`) directly from character offsets, while `structure_aware` composes whole units explicitly. Rejected: substring matching (`unit.text in chunk.text`), which falsely credits duplicate short rows or numbers appearing elsewhere on the page, and separate input formats per chunker, which confound rendering differences with splitting strategy.

### Repeated Markdown headers and a bounded pre-table context budget

When a table exceeds `budget` tokens, `table_chunks` packs consecutive whole rows greedily and repeats both `page.header` and the Markdown separator line at the top of every piece so no row is separated from its column labels. In `structure+context`, the sentence immediately preceding the table is prepended to each table piece, capped at `budget // 4` tokens (`64` at `256`, `32` at `128`), and dropped on any piece where header + one row + context would exceed `budget`. Every fallback (`context_dropped`, `rows_without_header`, `rows_cut`, `header_alone`, `separator_dropped`) is counted in `results/` rather than hidden. Rejected: splitting oversized rows silently or letting an unconstrained lead-in paragraph starve table rows of token budget at `128` tokens.

### Leave off the separator line when it would separate the header

The Markdown separator line carries no evidence unit. Counting it in the budget used to put the header in its own chunk, and drop the context sentence, even when the header and the row (and sometimes that sentence) fit without the line. `table_chunks` now leaves the separator off in that case and keeps packing whole rows under the header. The separator stays on every piece where it fits, because a piece that fits should remain ordinary Markdown. Rejected: always omitting the separator, and keeping the header in a chunk of its own whenever the separator did not fit. The published FinQA counts were not recomputed.

### Evidence-intact metric alongside evidence recall

`recall@k` measures whether gold units appear across the top-`k` chunks, whereas `intact@k` requires a single chunk among the top `k` to contain *all* gold units plus `table_0` whenever any gold unit is a table row (`tachunk/metrics.py`). That operationalizes whether a downstream reader receives self-contained evidence without cross-chunk table reassembly, and exposes the structural trade-off on mixed text+table questions (`intact@5 = 0` for `structure` without context). Rejected: page-level hit rate alone (`page@5`), which credits chunks from the right page that miss the answer rows entirely.

### Page-clustered paired bootstrap and sign-flip tests

FinQA averages roughly three questions per report page (`1,147` test questions across `380` pages). Questions on the same page share table geometry and splitting boundaries, so question-level resampling understates variance. `tachunk/stats.py` aggregates per-question differences `A - B` to page-level cluster sums and cluster sizes, then runs both a `10,000`-draw cluster bootstrap (weighting by cluster question counts so the estimand stays the per-question mean difference) and a `10,000`-draw page-clustered sign-flip test (`p >= 1 / 10,001`). Both clustered and naive per-question intervals are reported side by side in `README.md`. Rejected: unclustered paired t-tests or question-level bootstrap alone, which produce overly narrow intervals when questions on the same page move together.

## Checks and CI

### pre-commit runs the checks

One file, `.pre-commit-config.yaml`, lists every check with a pinned version. The same hooks run locally before each commit and in CI on every push (job `pre-commit` in `.github/workflows/ci.yml`), so a check cannot pass in one place and fail in the other. Rejected: a Makefile or a script, which runs only when someone remembers it, and pre-commit.ci, which needs a GitHub App with write access to the repository.

### Basic file checks (pre-commit-hooks)

`check-yaml` and `check-toml` stop config files that would not parse, `check-merge-conflict` stops leftover conflict markers, `check-added-large-files` stops a file over 500 kB from being committed by accident, and two fixers remove trailing spaces and add the final newline, so diffs show only real changes. No hook touches `results/`: those files are written by code and must stay byte for byte as it wrote them.

### ruff check and ruff format

One fast tool for lint, import order and formatting. It used to run as a step of the test job; now it runs once, in the pre-commit job, at the same version (0.17.6) as in `requirements-dev.txt`. Rejected: flake8, isort and black, three tools for what ruff does alone.

### Strict static typing, dead-code detection, and module boundaries

`mypy --strict` (`2.4.1`) checks all `tachunk/` and `tests/` modules (`tachunk/py.typed` marks the package as typed, and `tachunk/metrics.py` types ranked chunks structurally via `Protocol` so unit tests stay decoupled from chunker internals). `vulture` (`2.16`) flags unused functions, variables, and settings, and `import-linter` (`2.17`) enforces a five-layer architecture (`__main__ -> report | run -> compare | finqa | chunkers | metrics -> fetch | document | tokens | stats | machine -> settings`) plus mutual independence of `chunkers`, `metrics`, `stats`, `finqa`, and `machine`. Rejected: leaving `mypy` off or relying on visual review to keep retrieval metrics, statistics, and chunking logic decoupled.

### typos

Finds misspelled words in code, comments and the README. It knows a list of common misspellings and flags nothing else, so most names and units pass. It only reports: a German word or a name that looks like a misspelling would otherwise be "corrected" in place. `pyproject.toml` lets through the German summary of the README. Rejected: codespell, which does the same with a longer list of exceptions to keep.

### actionlint

Checks the workflow files before they are pushed: syntax, `${{ }}` expressions, the inputs of known actions, and every `run:` script through ShellCheck where ShellCheck is installed (as on GitHub's runners). Rejected: finding these errors only when a run fails.

### zizmor

Security checks for the workflows: actions not pinned to a commit, the checkout token left in the workspace, permissions wider than needed, values from outside pasted into shell commands. Rejected: reviewing workflows by eye only; zizmor knows the attacks that have hit real projects and runs on every change.

### gitleaks

Stops a commit that contains a key, a token or a password. Before a commit it reads what is staged; in CI, where nothing is staged, the step "No secret in any commit" reads the whole history (hence `fetch-depth: 0`). GitHub's secret scanning and push protection are on as well, but they act only when a commit reaches GitHub; gitleaks stops it before it leaves the machine. Rejected: the gitleaks GitHub Action, a second copy of the same tool with a version of its own to keep up to date.

### Coverage in the run summary

The tests run under coverage.py (`coverage run -m pytest`, with branch coverage), and `coverage report --format=markdown` writes the table into the run summary, so every run shows what the tests reach. Coverage counts the package `tachunk/`; its command line and smoke pipeline run in the smoke step, while `test_report_tables_match_committed_readme` verifies that all 13 Markdown tables in `README.md` match `results/` verbatim. The floor `fail_under = 70` in `pyproject.toml` fails the run when coverage drops. Rejected: Codecov, a third-party app with a token; coverage comments on pull requests, which need a bot with write access; pytest-cov, a plugin for what one more command does.

### pip-audit

`.github/workflows/pip-audit.yml` installs the packages the way CI installs them for the tests and checks every installed package, the dependencies of the dependencies included, against the Python advisory database: on pull requests, on pushes to `main` and every Monday, because new advisories appear without any change here. Packages it cannot check are listed as skipped: the CPU build of PyTorch, whose version ends in `+cpu`. PyTorch needs setuptools on Python 3.12, and the PyTorch CPU index offers it only up to 78.1.0, which has known advisories, so `requirements-dev.txt` pins setuptools 84.2.1 from PyPI; `requirements.txt`, the versions of the published run, is unchanged. Rejected: Dependabot alerts alone, which see only the packages named in the requirement files, and `pypa/gh-action-pip-audit`, a wrapper around the same tool whose last release is from August 2024.

### Actions pinned to commit SHAs

A tag such as `v7` can be moved to other code; a commit SHA cannot. The version stays as a comment, and Dependabot updates both. Every checkout sets `persist-credentials: false`, because no job pushes, and the token of every job may only read the repository (`contents: read`); only the CodeQL job may also write its findings (`security-events: write`). Rejected: tags, which trust the action's owner and everyone who can push to it.

### Dependabot

Once a week, one grouped pull request per ecosystem: GitHub Actions, the pre-commit hooks and pip (`requirements*.txt`). A release is proposed only when it is seven days old, so a broken or hijacked release is usually withdrawn before it gets here. `requirements.txt` holds the versions of the published run, and `results/manifest.json` records them again. Its pull requests are never merged automatically: a bump to one of these pins needs a new run first, and is merged together with that run's results or closed. Rejected: Renovate, which needs an app, and updating by hand, which does not happen.

### CodeQL

GitHub's code scanning for the Python code: injection, path traversal, unsafe deserialisation, weak cryptography. It runs on pushes to `main` and on pull requests, and its findings appear under Security > Code scanning. Rejected: Bandit, which looks at one statement at a time, while CodeQL follows a value from where it enters to where it is used.

### CONTRIBUTING.md

The contributor guide (setup, checks, layout, rules for every change) is `CONTRIBUTING.md`, the file GitHub links when someone opens an issue or a pull request. Rejected: rules spread over the README, where nobody looks for them before a change.

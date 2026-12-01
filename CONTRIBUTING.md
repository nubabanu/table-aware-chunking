# Working on this repository

How to set it up, run the checks and make a change. Why each tool and setting is
there: [DECISIONS.md](DECISIONS.md).

## Set up, test, lint

```bash
python -m venv .venv && . .venv/bin/activate         # Python 3.12
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
pip install pre-commit==4.7.0 && pre-commit install  # hooks run before every commit
pytest -q
mypy
vulture
PYTHONPATH=. lint-imports
coverage run -m pytest -q && coverage report         # with coverage, as in CI
python -m tachunk smoke                              # 8 questions against 32 pages
pre-commit run --all-files                           # every hook, as CI runs them
```

## Layout

- `tachunk/`: the package: the chunkers, the rendering of the pages, the FinQA download, metrics, statistics. `python -m tachunk` runs `run`, `compare`, `report` and `smoke`.
- `results/`: one file per configuration in `results/e5-small/`, `comparisons.json`, `manifest.json` and `questions.json`.
- `tests/`: the tests.

The README has a table of the files.

## Rules for every change

- Every number in the README comes from a file in `results/`; `python -m tachunk report` prints the tables from them. Never type a number by hand.
- Result files are written by the code. Never edit one by hand; run the code again.
- No dead code: no unused functions, arguments, settings or commented-out code.
- Comments say why the code does something, not what it does.
- A new dependency, tool, limit or threshold gets a short entry in DECISIONS.md: why, and which alternative was rejected.

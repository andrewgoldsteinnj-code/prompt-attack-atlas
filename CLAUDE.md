# Prompt attack atlas: rules for Claude Code

Read DECISIONS.md before starting work. Log finished work in PROGRESS.md.

## Rules
- Build fresh. No code, data or client details from any company or college. Public datasets only, each listed in `atlas/data.py` and `results/data_manifest.json` with its licence tag and revision. Check the licence before adding one.
- No secrets ever. Never commit keys, tokens or .env files.
- Never commit raw dataset files. `data/` is ignored. `python -m atlas.data` recreates it.
- Pure Python, standard library only. No paid API. Ask Andrew before adding a dependency (scikit-learn, numpy, a transformer library) or anything that costs money.
- Every number in the README comes from `results/results.json`. Rebuild with `python -m atlas.run` then `python -m atlas.readme`. A test checks the README block is current.
- Report weak and negative results. Do not tune settings to improve a number, and say when a number is flattered (see the leakage check).
- Synthetic data is labeled synthetic. Never present it as real logs.
- Plain writing: no em dashes, no filler. A test checks the em dash rule.
- The README says it was built with Claude Code and reviewed by Andrew Goldstein, and lists known limits.
- Andrew reviews and merges every change. Small and done beats big. New ideas go in NEXT.md.

## Workflow
- Work on a feature branch and open a draft PR. Never push to main.
- Tests must pass before finishing: `python -m pytest -q`. Tests use tiny made-up inputs and need no network or data files, except the checks on committed results.
- Before every push or PR, run `scripts/check.sh` and paste its summary block into the PR description. GitHub Actions may be unavailable, so don't rely on it.
- Dev tools: `pip install -r requirements-dev.txt`.

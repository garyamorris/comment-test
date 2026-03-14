# Repository Guidance

## Purpose

This repo is a set of small, single-file Python demos for applying AI techniques to
live YouTube comments as they arrive. The core themes are:

- grouping comments into story moments
- scoring or grouping sentiment
- showing retrieval patterns that go beyond raw embeddings

## Working Style

- Keep each sample self-contained in one Python file whenever possible.
- Prefer top-down scripts with small helper functions over multi-file abstractions.
- Use hard-coded sample comments when that makes the idea easier to follow.
- Optimize for readability and teaching value before optimization or reuse.

## Naming

- `youtube_*.py` is for YouTube comment, live moment, and retrieval demos.
- `review_*.py` is for smaller generic sentiment or clustering building blocks.
- Filenames should describe the technique, not the history of the experiment.

## Editing Rules

- Preserve the simple "read one file and understand it" structure.
- Add comments only when they clarify the technique or the retrieval flow.
- Avoid introducing frameworks, packages, or folders unless the repo clearly needs them.
- If a script makes OpenAI calls per comment, call that out in code comments or docs.

## Execution Assumptions

- Scripts assume Python plus `openai`, `numpy`, and `scikit-learn`.
- Scripts are demos first, production systems second.
- Most scripts are meant to be run directly with `py -3 <script_name>.py`.

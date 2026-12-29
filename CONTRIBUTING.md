# Contributing to Auto ML Pipeline

Thanks for helping improve Auto ML Pipeline.

## Local setup

Copy `.env.example` to `.env`, replace every placeholder with local values, and follow the README/Docker Compose setup. Generate your own Airflow Fernet key; never reuse a committed example value.

## Tests

Run:

```bash
python -m pytest -q
```

## Pull requests

- Fork the repository and create a focused branch.
- Keep changes small and explain the problem, change, and test result.
- Add or update tests when behaviour changes.
- Update the README when setup, behaviour, or limitations change.
- Never commit `.env` files, API keys, passwords, private data, or generated outputs.

## Issues

Include steps to reproduce, expected behaviour, actual behaviour, and relevant logs with secrets removed.

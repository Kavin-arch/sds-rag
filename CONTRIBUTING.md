# Contributing

Thanks for helping improve SDS Intelligence. Keep changes focused and describe user-visible effects, especially for retrieval, indexing, and safety-related answers.

## Before opening a pull request

1. Install backend development dependencies with `python -m pip install -r backend/requirements-dev.txt`.
2. Run `python -m pytest backend/tests`.
3. Run `npm ci` and `npm run build` from `frontend/` when frontend files change.
4. Update docs when setup, configuration, or behavior changes.

Do not commit credentials, `.env` files, private SDS PDFs, or local databases. Include tests for bug fixes where practical. For retrieval changes, describe evaluation cases and expected effects.

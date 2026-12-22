# Drone Security Analyst Agent: working rules

## 1. SPEC.md is the contract
- Read `SPEC.md` before changing code. Follow its architecture, schemas, file list, endpoints, rules and acceptance criteria exactly.
- If code and spec disagree, fix the code. If the spec looks wrong or impossible, say so and ask before deviating. Never edit `SPEC.md` without being asked.
- Core rule: the vision model only perceives. Deterministic code counts visits, measures dwell and raises alerts.
- Drone actions are recommendations, never flight commands.

## 2. Models
- Use the `google-genai` SDK: `gemini-3.5-flash-lite` for vision and Q&A, `gemini-embedding-001` for embeddings, only when `GEMINI_API_KEY` is set.
- Model IDs live in one place (`agent.py`) and can be overridden with `GEMINI_MODEL` and `GEMINI_EMBED_MODEL`.
- Without a key, or when a call fails, degrade gracefully: replay VLM for built-in scenarios, FTS5 plus precomputed vectors for search, SQL templates for answers. Replay never stands in for an upload.
- Status as of December 2026: `gemini-embedding-001` replaced the retired `text-embedding-004` in the spec and shuts down on 14 May 2028. `gemini-2.5-flash` returns 404 "no longer available to new users", so the default is `gemini-3.5-flash-lite` (verified with a live call on 22 Dec 2026). See https://aistudio.google.com/docs/deprecations
- Only compare vectors that share the same `frames.embed_model`.

## 3. Secrets
- Never hardcode API keys, tokens or passwords, in code, tests, fixtures, docs or logs. Read them from environment variables only.
- Never commit `.env` files or database files.

## 4. Verify before finishing
- Run the automated tests and report the real result before saying a task is done:
  ```bash
  python -m pytest tests -q
  ```
- Add or update tests with every behaviour change. Tests must pass with no `GEMINI_API_KEY` and no network.
- Say plainly what was not verified, for example live Gemini calls when no key is available.

## Run locally
```bash
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

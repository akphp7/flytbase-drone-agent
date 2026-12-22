---
title: Drone Security Analyst
emoji: 🛸
sdk: docker
app_port: 7860
---

# flytbase-drone-agent

A property owner gets immediate alerts and searchable memory of what the docked drone saw. The vision
model only perceives; deterministic code counts visits, measures dwell and raises alerts. Drone actions
are recommendations, never flight commands. [SPEC.md](SPEC.md) is the contract.

## Run locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Open http://localhost:8000. The first start replays the 24h property shift, so the console is already
populated. Tests need no API key and no network:

```bash
python -m pytest tests -q
```

With Docker:

```bash
docker build -t drone-agent . && docker run --rm -p 8000:7860 -v drone-data:/data drone-agent
```

## Configuration

| Variable               | Default                                    | Purpose                                          |
| ---------------------- | ------------------------------------------ | ------------------------------------------------ |
| `GEMINI_API_KEY`       | unset                                      | Live uploads, embeddings and Q&A. Else replay.   |
| `DB_PATH`              | `/data/drone.db` if `/data` is writable, else `./drone.db` | SQLite file.                  |
| `MAX_DAILY_LIVE_CALLS` | 200                                        | Cap on Gemini calls per UTC day.                 |
| `AUTO_SEED`            | 1                                          | `0` skips the demo run on an empty database.     |
| `GEMINI_MODEL`         | `gemini-3.5-flash-lite`                    | Vision and Q&A model.                            |
| `GEMINI_EMBED_MODEL`   | `gemini-embedding-001`                     | Embedding model.                                 |

Never commit a key: set it as an environment variable or a host secret.

## What survives a restart

Runs, frames, alerts, acknowledgements, dispatches, the guardrail policy, playback pace and the day's live
call count are all in SQLite. A run that was still processing is marked `interrupted`. Runs older than 7
days are deleted, with everything that belongs to them. The History (7d) menu reopens any run in between.

This holds only if the database file is on storage that survives the restart.

## Before you make it public

There is no authentication. Anyone who can open the URL can list every run, **including other people's
uploaded footage**, and can change the policy, acknowledge alerts and spend the day's live calls. Keep the
deployment private, or leave `GEMINI_API_KEY` unset (uploads are then off), unless that is acceptable.

Run one instance with one worker: a second process would mark the first one's runs as interrupted.

## Deploy on Render

`render.yaml` defines a Docker web service with a 1 GB disk at `/data`.

1. Push this repository to GitHub.
2. In Render, choose **New > Blueprint** and select the repository.
3. Enter `GEMINI_API_KEY` when asked, or leave it empty.

A disk needs a paid instance. For a free trial, delete the `disk` block and the `DB_PATH` entry and set
`plan: free`: the app works, but a restart or sleep loses the database and the demo run is seeded again.

## Deploy on Hugging Face Spaces

1. Create a Space with the **Docker** SDK. The front matter above sets the port.
2. Push this repository to the Space:

   ```bash
   git remote add space https://huggingface.co/spaces/<user>/<space>
   ```

   ```bash
   git push space main
   ```

3. Under **Settings > Variables and secrets**, add `GEMINI_API_KEY` as a secret (optional).
4. To keep data across restarts, attach a **Storage Bucket** under the Space settings, read-write, with
   mount path `/data`. Hugging Face bills bucket storage.

Without a bucket the Space's disk is ephemeral. **SQLite on a bucket has not been tested here.** A bucket
is a mounted object store rather than a local disk, its documentation does not cover databases, and
[SQLite's WAL mode does not work over network filesystems](https://www.sqlite.org/wal.html). If you see
`database is locked` or `disk I/O error`, set `DB_PATH=/app/drone.db` (ephemeral), or use the Render disk
when the history has to last.

Open the direct `https://<user>-<space>.hf.space` URL: inside the huggingface.co frame a browser may block
the session cookie that groups a day's uploads.

# YouTube News (Tally)

A local tool that collects the latest videos from the YouTube channels you follow, groups them, and gives you a daily digest with summaries. Everything runs on your own machine.

## Features

- **Channel feed**: reads each channel's RSS feed (no API key needed), with a cache so channels are not refetched too often.
- **Local web UI**: a page served at `http://127.0.0.1:8765` to browse new videos by section.
- **Grouping**: related stories are clustered using TF-IDF and title analysis (`cluster.py`, `titlenlp.py`).
- **Summaries**: transcripts are summarized with a local model through [Ollama](https://ollama.com).
- **Daily digest**: `digest.py` builds the top stories into `digests/` (HTML, text, and JSON), and can send it to Telegram.
- **Optional local AI**: embeddings and search through BGE-M3 (see `docs/ai.md`). If it is not set up, the app falls back to its rule-based methods.
- **Title classification with jev** (optional): with `[ai] classify_backend = "jev"`, clickbait, promo and recap checks run on a local jev decision server on the CPU (`~/apps/jev/start-jev.sh`, port 8017), leaving the GPU to Ollama. `run.sh` starts it when the script is found (override the path with `TALLY_JEV_START`). If jev is not running, classification uses Ollama.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) with a model for summaries (default in `config.toml`: `gemma4:e4b`). Optional.
- `youtube-transcript-api` for transcripts. Install it into the local folder:

  ```bash
  pip install --target .vendor youtube-transcript-api
  ```

- `torch` only if you use the local BGE-M3 embeddings.

## Quick start

1. Add channels to `channels.txt`, one per line.
2. Start the app:

   ```bash
   ./run.sh              # starts Ollama if needed, runs the server, opens the browser
   ./run.sh --no-open    # same, without opening the browser
   ./run.sh 9000         # use a different port
   ```

3. To build a digest from the command line:

   ```bash
   python3 digest.py --no-send    # build and save to digests/
   python3 digest.py --offline    # use the local database only, no network fetch
   ```

## Configuration

All settings are in `config.toml`. Every value is optional, and the file lists the defaults. Priority order: command-line flags, then environment variables (such as `TALLY_PORT`), then `config.toml`.

Telegram delivery needs two parts:
- the chat ID in `config.toml` under `[digest] telegram_chat`
- the bot token in the `TALLY_TELEGRAM_TOKEN` environment variable. The token is never written to a file.

The server has no login. Keep `host = "127.0.0.1"` unless you add protection first.

## Project layout

| File | Purpose |
| --- | --- |
| `server.py` | Local web server and API |
| `latest.py` | Fetches channel feeds and transcripts |
| `db.py` | SQLite storage (`tally.db`) |
| `cluster.py`, `titlenlp.py` | Story grouping and title analysis |
| `summarize.py`, `llm.py` | Summaries through Ollama |
| `ai.py`, `embed_local.py`, `rag.py` | Optional local AI features |
| `digest.py` | Daily digest builder |
| `mute.py`, `prefs.py` | Muted channels and preferences |
| `web/index.html` | Web interface |
| `test_*.py` | Tests |

## Running tests

```bash
python3 -m pytest
```

## Notes

- Generated data is not committed: the database, caches, logs, and `digests/` are listed in `.gitignore`.
- `channels.txt` is included as a starting list. Edit it to match your own subscriptions.

## License

No license has been chosen yet.

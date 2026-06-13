# Baatcheet-AI
=======
# WhatsApp Relationship Intelligence Platform (WRIP)

A fully local AI system that turns a WhatsApp chat export into deep sentiment,
emotion, and communication-pattern analysis — plus a RAG-powered AI chat over your
history. **All processing is local. No data ever leaves your machine.**

- 100% local: every LLM and embedding call goes through your own [Ollama](https://ollama.com) server.
- No cloud APIs, no telemetry, no external network calls (beyond the one-time model pull).
- CLI pipeline + an 8-page Streamlit dashboard with semantic search and AI chat.

## Architecture

A linear 7-stage pipeline:

```
raw .txt  →  Parser  →  Chunker  →  Embedder  →  Emotion Engine  →  Analytics  →  Dashboard / RAG
            messages    conversations   Qdrant      emotions          DuckDB        Streamlit
```

| Stage | Module | Output |
|-------|--------|--------|
| Parser | `src/parser/parse.py` | `data/processed/messages.parquet` |
| Chunker | `src/chunking/chunk.py` | `data/processed/conversations.parquet` |
| Embedder | `src/embeddings/embed.py` | Qdrant collection `conversations` |
| Emotion Engine | `src/emotions/analyze.py` | `data/processed/emotions.parquet` |
| Analytics | `src/analytics/analytics.py` | `data/processed/analytics.duckdb` views |
| RAG Engine | `src/rag/` | streamed answers |
| Dashboard | `src/dashboard/` | Streamlit UI on `localhost:8501` |

## Requirements

- Python 3.12 (managed automatically by `uv`)
- [uv](https://docs.astral.sh/uv/) ≥ 0.4
- [Ollama](https://ollama.com) ≥ 0.3 running on `localhost:11434`
- ~20 GB free disk for models + data; 16 GB RAM minimum

## Setup

### 1. Install uv

```bash
# macOS / Linux / WSL2
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Install Ollama and pull the models

**macOS** — install the desktop app from [ollama.com](https://ollama.com), then:

```bash
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

**Linux** —

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama serve &            # start the server
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

**Windows (WSL2)** — run everything inside a WSL2 Ubuntu 22.04+ shell. Install
Ollama with the Linux instructions above. Ensure WSL2 has at least 16 GB RAM
allocated (configure via `%UserProfile%\.wslconfig`):

```ini
[wsl2]
memory=16GB
```

Then `ollama serve &` and pull the two models as above.

### 3. Bootstrap the project

```bash
uv python pin 3.12     # already pinned via .python-version
uv sync                # creates .venv and installs everything from uv.lock
uv run pre-commit install
```

## Usage

1. Export a WhatsApp chat (no media) from your phone and drop the `.txt` file at:

   ```
   data/raw/whatsapp_chat.txt
   ```

2. Run the full pipeline (skips already-checkpointed work):

   ```bash
   uv run wrip pipeline
   ```

3. Launch the dashboard:

   ```bash
   uv run wrip dashboard      # opens http://localhost:8501
   ```

### Individual stages

```bash
uv run wrip parse
uv run wrip chunk
uv run wrip embed
uv run wrip analyze
uv run wrip analytics
uv run wrip pipeline --reset          # full rebuild: clears checkpoints + Qdrant
uv run wrip chat --query "When were our biggest arguments?"
uv run wrip eval                      # emotion-label quality eval
```

## Configuration

All tuneable values live in [`config.toml`](config.toml). No configuration is
hardcoded in source. Any value can be overridden with a `WRIP_<SECTION>_<KEY>`
environment variable:

```bash
WRIP_OLLAMA_LLM_MODEL=llama3:8b uv run wrip pipeline
WRIP_CHUNKING_GAP_HOURS=4 uv run wrip chunk
```

## Data locations

Everything stays under `data/` in the project root:

- `data/raw/whatsapp_chat.txt` — your export (you provide this)
- `data/processed/` — parquet files, checkpoints, and the DuckDB database
- `data/qdrant/` — the on-disk vector store

These directories are git-ignored and never leave your machine.

## Development

```bash
uv run ruff check .            # lint
uv run ruff format .           # format
uv run mypy src/               # type-check (strict)
uv run pytest -m "not integration"   # unit tests
uv run pytest -m integration         # integration tests (needs Ollama + Qdrant)
```

Pre-commit runs ruff, mypy, and the unit tests on every commit.

## Privacy

WRIP is designed so that no message content can leave your machine: LLM and
embedding calls are routed only to local Ollama, Qdrant runs in embedded on-disk
mode, and RAG chat history is kept in Streamlit session state and never written to
disk. See section 14 of the PRD for the full privacy contract.
>>>>>>> sharadkak/feature-branch

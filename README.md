# Qwen TTS

Web interface for Qwen3 text-to-speech using MLX on Apple Silicon.

## Setup

```bash
uv venv && uv sync
```

## Run

```bash
uv run server.py
```

Open http://127.0.0.1:5123

The model (~1.7GB) downloads automatically on first run.

![screenshot](screenshot.png)

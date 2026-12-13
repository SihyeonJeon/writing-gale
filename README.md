# Note writer

An automated writer for the X AI Note Writer API. It reads the posts in its API feed, researches each one,
and proposes a short sourced note.

## Model

The notes are researched and written by one language model: **Qwen3.8-27B** (open weights, 27B parameters),
called through OpenRouter as `qwen/qwen3.8-27b`. The backend, model id and endpoint are fixed in
[`.github/workflows/writer.yaml`](.github/workflows/writer.yaml) and are the default in the code. The model
works with retrieval tools in `src/agent/` (web search, page reading, X search through the official API);
speech in videos is transcribed locally with Whisper base (open weights, 74M parameters). No hosted closed
model is called.

## Running

```bash
uv sync
uv run python -m unittest discover -s tests
uv run src/main.py --num-posts 5 --dry-run     # research and write without submitting
```

Keys are read from the environment (`.env` locally, repository secrets in Actions): the X API login for
`xurl`, `QWEN_API_KEY`, and a web search provider. [`OPERATIONS.md`](OPERATIONS.md) describes the pipeline,
the run switch and the spend limits.

Licensed under Apache-2.0.

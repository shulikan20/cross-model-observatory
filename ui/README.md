# Lab UI

Read-only view of the engine's outputs: hypothesis board, runs (with reproduce commands), job queue across
machines, lab notebook, and the Atlas (precomputed views in `runs/views/`). The UI never computes results.

Start (from the repo root, with the Python env active):
```bash
bash ui/start.sh
```
Then open http://localhost:3000. API: http://localhost:8000/docs.

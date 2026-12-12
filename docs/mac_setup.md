# Mac worker setup (one time)

1. Clone the repository on the branch the lab uses:
   ```bash
   git clone -b claude/loving-noether-e0d8bo https://github.com/shulikan20/cross-model-observatory.git ~/cross-model-observatory
   ```
2. Create a Python environment and install the dependencies (Apple Silicon: the default torch wheel has MPS):
   ```bash
   cd ~/cross-model-observatory && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
   ```
3. In the Claude desktop app: **Settings → Claude Code → Remote Control**, turn it on and add the folder `~/cross-model-observatory`.
4. Keep the Mac awake and on power while it works (System Settings → Battery/Energy: prevent sleep when the display is off).

The cloud session then attaches to that folder and runs `python3 scripts/worker.py --name mac`.
Results are committed and pushed every 20 minutes and after each job (scripts/worker.py), so a closed lid
or restart loses at most the last 20 minutes of one job.

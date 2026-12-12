#!/usr/bin/env bash
# Resume the experiment queue after a container restart (or start it). Every step is idempotent:
# finished runs (results.json present) are skipped, finished pairs/stages are skipped inside each
# experiment, and finished model batches are reloaded from cache/memo (lab/memo.py), so a restart
# costs at most one batch. Steps run one at a time, in this order.
#   bash scripts/resume_all.sh            # foreground
#   nohup bash scripts/resume_all.sh &    # background; progress in runs/queue_log.txt
set -u
cd "$(dirname "$0")/.."
LOG=runs/queue_log.txt
if pgrep -f "experiments\.(m1_platos_key|m1x_knowledge|r1_readout|b[1-5]_)" >/dev/null; then
  echo "an experiment is already running:"; pgrep -af "experiments\." ; exit 1
fi
step() {  # step <name> <done-file> <command...>
  local name=$1 done=$2; shift 2
  if [ -e "$done" ]; then echo "$(date '+%F %T') skip $name (done)" | tee -a "$LOG"; return 0; fi
  echo "$(date '+%F %T') start $name: $*" | tee -a "$LOG"
  if "$@" >> "runs/queue_${name}.out" 2>&1; then
    echo "$(date '+%F %T') done $name" | tee -a "$LOG"
  else
    echo "$(date '+%F %T') FAILED $name (exit $?), see runs/queue_${name}.out; stopping" | tee -a "$LOG"; exit 1
  fi
}
step m1  runs/2026-12-11_m1-platos-key-v4/results.json       python3 -m experiments.m1_platos_key --config configs/m1.yaml --stages sweep,test,extras,report
step b5  runs/2026-12-11_b5-draft-heads/results.json          python3 -m experiments.b5_draft_heads --config configs/b5.yaml
step b1  runs/2026-12-11_b1-shared-specific/summary.json   python3 -m experiments.b1_shared_specific --config configs/b1.yaml
step b2  runs/2026-12-11_b2-pool-repair/results.json        python3 -m experiments.b2_pool_repair --config configs/b2.yaml
step b3  runs/2026-12-11_b3-incontext/results.json          python3 -m experiments.b3_incontext --config configs/b3.yaml
step b4  runs/2026-12-11_b4-latent-vs-text/results.json      python3 -m experiments.b4_latent_vs_text --config configs/b4.yaml
step m1x runs/2026-12-11_m1x-knowledge-vs-identity/results.json python3 -m experiments.m1x_knowledge --config configs/m1x.yaml
step r1  runs/2026-12-12_r1-readout-subspace/results.json python3 -m experiments.r1_readout_subspace --config configs/r1.yaml
# all backlog steps that run locally are queued above; B6 is a written proposal only
echo "$(date '+%F %T') queue finished" | tee -a "$LOG"

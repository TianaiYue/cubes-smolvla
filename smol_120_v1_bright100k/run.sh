#!/bin/bash
# Continue smol_120_v1 from step 20000 to 100000 with brightness jitter (0.8-1.2).
# Resumes from checkpoints/last each attempt, so a preempted job picks up where it stopped.
RUN=/orcd/pool/006/tianaiy/multi-agent-evolution/cubes_all/smol_120_v1_bright100k
V=/home/tianaiy/orcd/scratch/cubes_training
LOG=$RUN/train.log
export HF_HOME=$V/hf HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1

step() { $V/venv/bin/python -c "import json;print(json.load(open('$RUN/checkpoints/last/training_state/training_step.json'))['step'])"; }

for attempt in 1 2 3 4 5; do
  s=$(step)
  echo "=== attempt $attempt from step $s at $(date) ===" | tee -a $LOG
  [ "$s" -ge 100000 ] && break
  srun -p mit_preemptable --gres=gpu:h200:1 --cpus-per-task=8 --mem=64G --time=08:00:00 \
       --job-name=cubes_bright100k \
       $V/venv/bin/python -m lerobot.scripts.lerobot_train \
       --config_path=$RUN/checkpoints/last/pretrained_model/train_config.json --resume=true \
       >> $LOG 2>&1
  echo "=== srun exited $? at $(date), step now $(step) ===" | tee -a $LOG
  [ "$(step)" -le "$s" ] && [ "$attempt" -ge 2 ] && { echo "no progress twice, stopping" | tee -a $LOG; break; }
done
echo "=== done at $(date), final step $(step) ===" | tee -a $LOG

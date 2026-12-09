#!/bin/bash
# Scores finished answers with Jev every 30 min while generation runs; done records are skipped.
echo $$ > logs/score-loop.pid
source launchers/ucu-common.sh
export TYPESAFE_API_KEY="$(cat $HOME/.config/steering-transfer/jev-key)"
while true; do
  for family in "$@"; do
    echo "PASS $family $(date +%H:%M)"; $PYTHON run_long_context.py score $family || echo "SCORE FAILED $family"
    echo "JUDGED $family $(find results/$family/judgments -name "*.json" 2>/dev/null | wc -l)"
  done
  sleep 1800
done

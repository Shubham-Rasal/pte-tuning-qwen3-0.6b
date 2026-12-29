#!/usr/bin/env bash
# Extra runs after run_experiments.sh: LoRA learning-rate sweep (so the LoRA baseline is not under-tuned;
# the best LoRA by test NLL is used as the denominator of "% of LoRA gain", which is conservative for PTE)
# and a PTE swap variant with a 3x stronger KL-to-base regulariser applied every step.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}; M=${MODEL:-models/Qwen3-0.6B}; STEPS=${STEPS:-200}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
run() { local task=$1 name=$2; shift 2; local out=results/$task/$name.json
  if [ -f "$out" ]; then echo "skip $out"; return; fi; echo ">>> $task / $name"
  "$PY" train_eval.py --model_path "$M" --task "$task" --out_json "$out" "$@" 2>&1 \
    | grep -v -e Warning -e 'warnings.warn' -e 'Loading weights' | tee "logs/${task}_${name}.log" | grep -E "DONE"; }
for T in sql_json style_math; do
  run $T lora_r8_lr2e-4 --method lora --lora_rank 8 --lr 2e-4 --steps $STEPS
  run $T lora_r8_lr5e-4 --method lora --lora_rank 8 --lr 5e-4 --steps $STEPS
  run $T lora_r8_lr1e-3 --method lora --lora_rank 8 --lr 1e-3 --steps $STEPS
  run $T lora_r8_lr5e-3 --method lora --lora_rank 8 --lr 5e-3 --steps $STEPS
  run $T pte_swap_g16_kl05 --method pte --mode swap --group_size 16 --steps $STEPS --lambda_kl 0.5 --kl_every 1 \
      --export_pte adapters/${T}_swap_g16_kl05.pte
done
echo "extra done"

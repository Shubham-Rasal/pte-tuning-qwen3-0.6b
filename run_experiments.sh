#!/usr/bin/env bash
# Train + evaluate every method on both tasks (macOS: MPS if available, else CPU).
# Usage: ./run_experiments.sh [task ...]       default: sql_json style_math
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
M=${MODEL:-models/Qwen3-0.6B}
STEPS=${STEPS:-200}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p results logs adapters
TASKS=("$@"); [ ${#TASKS[@]} -eq 0 ] && TASKS=(sql_json style_math)

run() {  # run <task> <name> <args...>
  local task=$1 name=$2; shift 2
  local out=results/$task/$name.json
  if [ -f "$out" ]; then echo "skip $out (exists)"; return; fi
  echo ">>> $task / $name"
  "$PY" train_eval.py --model_path "$M" --task "$task" --out_json "$out" "$@" 2>&1 \
    | grep -v -e Warning -e 'warnings.warn' -e 'Loading weights' | tee "logs/${task}_${name}.log" | grep -E "DONE|step +(1|100|200)/"
}

for T in "${TASKS[@]}"; do
  run $T base            --method base
  # PTE: swap mode (= released 8B adapters), repo defaults (G=32, budget 4092, lambda_kl 0.15)
  run $T pte_swap_g32    --method pte --mode swap  --group_size 32 --steps $STEPS --export_pte adapters/${T}_swap_g32.pte
  # PTE swap with smaller groups: 2x more groups -> up to 768 swaps (8 layers x 96 groups)
  run $T pte_swap_g16    --method pte --mode swap  --group_size 16 --steps $STEPS --export_pte adapters/${T}_swap_g16.pte
  # PTE remap mode, budget 4092 entries (32 KiB max file)
  run $T pte_remap_g32   --method pte --mode remap --group_size 32 --steps $STEPS --export_pte adapters/${T}_remap_g32.pte
  # Random controls with the same mode / grouping / size as the trained adapters
  run $T random_swap_g32 --method random_pte --mode swap  --group_size 32 --export_pte adapters/${T}_random_swap_g32.pte
  run $T random_remap_g32 --method random_pte --mode remap --group_size 32 --budget 4092 --export_pte adapters/${T}_random_remap_g32.pte
  # LoRA rank-8 on the exact same 8 gate_proj layers, same steps / grad_accum / data
  run $T lora_r8         --method lora --lora_rank 8 --lr 2e-3 --steps $STEPS --save_lora adapters/${T}_lora_r8.pt
done
echo "all done"

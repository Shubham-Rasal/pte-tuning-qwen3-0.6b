#!/usr/bin/env bash
# Runs INSIDE the Linux container (see linux/docker_run.sh). Proves the OS-level MMU path:
#   page size check -> build libpte_mmu.so + pte_mmu_demo -> native C proof -> live Qwen3-0.6B MMU runs
#   -> 3-process shared-memory demo. Writes results/linux/*.json and logs/linux_*.log.
set -euo pipefail
cd /work
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore
PS=$(getconf PAGE_SIZE)
echo "uname: $(uname -srm) | getconf PAGE_SIZE=$PS | vm.max_map_count=$(cat /proc/sys/vm/max_map_count) | nproc=$(nproc)"
if [ "$PS" != "4096" ]; then echo "FATAL: this kernel uses $PS-byte pages; 4-KiB page remapping is impossible here." >&2; exit 2; fi
mkdir -p build results/linux logs
{ echo "{\"uname\": \"$(uname -srm)\", \"page_size\": $PS, \"max_map_count\": $(cat /proc/sys/vm/max_map_count), \"nproc\": $(nproc),"
  echo " \"mem_total_kB\": $(awk '/MemTotal/{print $2}' /proc/meminfo)}"; } > results/linux/env.json

gcc -O2 -Wall -shared -fPIC libpte_mmu.c -o build/libpte_mmu.so
gcc -O3 -Wall -fopenmp pte_mmu_demo.c -o build/pte_mmu_demo -lm

A=${ADAPTER_A:-adapters/sql_json_swap_g16.pte}
B=${ADAPTER_B:-adapters/style_math_swap_g16.pte}
THREADS=${THREADS:-8}

echo "=== 1/4 native C proof (layer slot 0 of weights.bin, A=$A B=$B) ==="
OMP_NUM_THREADS=$THREADS ./build/pte_mmu_demo backing/weights.bin "$A" "$B" 0 results/linux/c_demo.json | tee logs/linux_c_demo.log

echo "=== 2/4 live Qwen3-0.6B, swap G=16 adapters (SQL -> Math), with MMU-path task eval ==="
python live_mmu_generate.py --adapter_a "$A" --adapter_b "$B" --group_size 16 --threads "$THREADS" \
  --out_json results/linux/live_mmu_swap_g16.json 2>&1 | grep -v -e 'Loading weights' | tee logs/linux_live_swap_g16.log

echo "=== 3/4 live Qwen3-0.6B, remap G=32 adapters (4092 entries each: worst-case switch cost) ==="
python live_mmu_generate.py --adapter_a adapters/sql_json_remap_g32.pte --adapter_b adapters/style_math_remap_g32.pte \
  --group_size 32 --threads "$THREADS" --out_json results/linux/live_mmu_remap_g32.json 2>&1 \
  | grep -v -e 'Loading weights' | tee logs/linux_live_remap_g32.log

echo "=== 4/4 three live processes (Base / A / B) sharing one copy of weights.bin ==="
python mmu_multiproc.py --adapter_a "$A" --adapter_b "$B" --threads 4 --out_json results/linux/multiproc.json 2>&1 \
  | grep -v -e 'Loading weights' | tee logs/linux_multiproc.log
echo "linux run complete"

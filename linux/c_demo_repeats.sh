#!/usr/bin/env bash
# Inside the container: re-run the native C proof N times (default 5) to show the spread of the tiny,
# cache-resident 6-MiB GEMV timings and of the single-layer hot-switch. Writes results/linux/c_demo_repeats.json
set -euo pipefail
cd /work; N=${N:-5}; THREADS=${THREADS:-8}
A=${ADAPTER_A:-adapters/sql_json_swap_g16.pte}; B=${ADAPTER_B:-adapters/style_math_swap_g16.pte}
mkdir -p build/rep
for i in $(seq 1 "$N"); do OMP_NUM_THREADS=$THREADS ./build/pte_mmu_demo backing/weights.bin "$A" "$B" 0 build/rep/$i.json >/dev/null; done
python - "$N" <<'PY'
import json, statistics, sys
runs = [json.load(open(f"build/rep/{i}.json")) for i in range(1, int(sys.argv[1]) + 1)]
keys = ["base", "mmu_adapter_a", "copy_adapter_a", "mmu_adapter_b", "copy_adapter_b"]
out = {"n_runs": len(runs), "per_run_gemv_median_ms": {k: [r["gemv_median_ms"][k] for r in runs] for k in keys},
       "hot_switch_ms": [r["hot_switch_ms"] for r in runs],
       "bitwise_mismatches": [r["bitwise_mismatches_a"] + r["bitwise_mismatches_b"] for r in runs],
       "sha256_unchanged_all": all(r["sha256_unchanged"] for r in runs)}
out["median_of_medians_ms"] = {k: statistics.median(v) for k, v in out["per_run_gemv_median_ms"].items()}
json.dump(out, open("results/linux/c_demo_repeats.json", "w"), indent=2)
print(json.dumps(out, indent=1))
PY

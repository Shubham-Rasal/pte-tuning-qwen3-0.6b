# Page-table fine-tuning on Qwen3-0.6B

**A fine-tune that never changes a weight.** The adapter is a 6 KB list of which 4 KB memory pages to swap. The model file stays byte-for-byte the same.

Model weights are read from disk in 4 KB blocks called pages, and the operating system keeps a table saying which page of the file appears at which memory address. This project trains a model by learning which pages should trade places. To load the fine-tune, you ask Linux to edit that table. Nothing is copied and nothing is overwritten.

![Every page the SQL adapter moves, layer by layer](assets/page_map.png)

*Blue pages are the ones the SQL adapter moves: 1,534 of the 12,288 pages in the 8 adapted layers. The adapter file is just the list of those pairs.*

| | Page swaps | LoRA (rank 8, same 8 layers) |
|---|---:|---:|
| Adapter size | **6.0 KiB** | 512 KiB |
| SQL to JSON, exact match | 46% | 71–83% |
| Styled math, exact match | 79% | 100% |
| Drift on general text | +21% / +27% | +4–9% / +3–9% |

*LoRA ranges cover learning rates 5e-4 and 1e-3. Exact match is on 24 held-out prompts, so one prompt is worth about 4 points.*

It also switches between two fine-tunes in **2.74 ms** and lets **three processes, each on a different fine-tune, share one copy of the adapted weights**. The catch is quality: at this model size, a tuned LoRA is clearly better.

![Adapter size, exact match and drift compared with LoRA](assets/results.png)

## Credit

The idea, the training method and most of the code are by [alesha-pro](https://github.com/alesha-pro) ([@superalesha](https://x.com/superalesha)):

- Original code (MIT, Qwen3-8B): [`weird-silicon/02-pte-tuning`](https://github.com/alesha-pro/weird-silicon/tree/main/02-pte-tuning)
- [Original post on X](https://x.com/superalesha/status/2133993585678917959)

This repo is my reproduction on a smaller model, Qwen3-0.6B (BF16), on a Mac. I added a learning-rate sweep for the LoRA baseline, random-swap controls, an arm64 port of the C demo, and extra bit-exactness checks. [My post on X](https://x.com/bluequbit/status/2134234253387002191) has the short version.

Every number here was measured on an Apple M4 Pro (24 GiB, macOS 26.5) for training and evaluation, plus a Docker Desktop Linux VM for the page-table part. Numbers from the original 8B run appear only in the [comparison](#comparison-with-the-upstream-claims).

## Results at a glance

| | Measured for Qwen3-0.6B |
|---|---|
| Adapter | **6,168 B (6.02 KiB)**, 767 swap pairs (SQL). **6,160 B**, 766 pairs (Math). G=16 swap mode. With the repo defaults (G=32) it is 3,104 B / 384 pairs. |
| vs LoRA r=8 on the same 8 layers | LoRA is 524,288 B (512 KiB BF16), so PTE is **85× smaller** (169× with G=32). |
| SQL→JSON (held-out) | NLL 1.769 → **0.056**, which is 98.7% of the best LoRA's NLL gain. **Valid JSON 100%. Exact match 45.8%** (LoRA 70.8–83.3%). |
| Style-Math (held-out) | NLL 1.168 → **0.036** (96.9% of LoRA gain). **Exact 79.2%** (LoRA 100%). |
| General-text PPL drift | **+21% / +27%** (LoRA best-NLL run: +9.4% / +8.6%). This is the main weakness at 0.6B. |
| Random swaps, same size | ≈0% of the gain (SQL +1.0%, Math −2.8%), +12% PPL drift. |
| Weights modified | **0 bytes.** SHA-256 of `weights.bin` and `model.safetensors` is identical before and after everything. |
| Linux MMU path (4-KiB pages, container) | MMU-visible bytes == explicit memcpy permutation (all 48 MiB). Logits MMU == memcpy == training simulation, **bit-exact**. Restore to base is bit-exact. |
| Hot-switch A→B (8 layers) | **2.74 ms** median (1,532 page remaps, n=50). Worst case, a 4,092-entry remap adapter: 7.24 ms. |
| 3 live processes (Base / SQL / Math) | Each maps all 48 MiB of `weights.bin`: `Shared_Clean` = 49,152 kB, `Private_Dirty` = **0 kB**. |

## How it works (short)

- Qwen3-0.6B `gate_proj` is `[3072, 1024]` BF16 = 6,291,456 B = **1,536 pages of 4 KiB** per layer. One row is 2,048 B, so each page holds 2 output rows.
- Adapted layers come from `pick_layers(28, 8, "upper_mid")`. That gives **[9, 11, 13, 15, 17, 19, 21, 23]**, not [10, …, 24]: start = 28 // 3 = 9, step = (26 − 9) // 7 = 2. Upstream's own 0.6B entry in `metrics.json` uses the same layers.
- Training is simulated in PyTorch. `PTEGateLinear` partitions each layer's pages into disjoint groups of G pages. Grouping is `norm_diverse`: pages are sorted by L2 norm and interleaved. Each group learns logits over "identity or one pairwise swap" (swap mode) or "which page fills each slot" (remap mode).
  - Training uses Gumbel noise and a straight-through estimator, with τ annealed 1.0 → 0.25.
  - Loss = task NLL + 0.15 × KL-to-base on general text (every 2nd step) + a budget penalty.
  - Results are then pruned to ≤ 4,092 entries and exported. Training code is unchanged from upstream.
- `.pte` format: 32-byte header (`PTEADPT1`, version, mode, page_bytes, n, hidden, intermediate), then n × (`uint32 dst_page`, `uint32 src_page`). Page indices are global within `weights.bin` (slot × 1536 + page).
- Applying an adapter: `mmap(va, size, PROT_READ, MAP_FIXED|MAP_SHARED, fd, 0)` resets to base. Then each entry does `mmap(va + dst*4096, 4096, …, fd, src*4096)`, plus the reverse mapping in swap mode. `torch.frombuffer` binds the 8 weight tensors onto that range with zero copies.

## Host OS caveat: why a Linux container is needed

Apple Silicon macOS uses **16-KiB** VM pages, and `mmap` offsets and addresses must be page-aligned. [`tools/macos_page_probe.c`](tools/macos_page_probe.c) shows it on this machine:

```
getpagesize=16384
4KiB MAP_FIXED at +4096 from off 8192: Invalid argument
16KiB MAP_FIXED from off 4096: Invalid argument
16KiB MAP_FIXED from off 32768: ok
```

So the 4-KiB MMU path **does not work natively on macOS**, and no claim here depends on it. Training and evaluation are pure PyTorch and ran natively on MPS. All OS-level work ran in Docker Desktop's Linux VM, which reports **`getconf PAGE_SIZE` = 4096** (Linux 6.12.67-linuxkit aarch64, 8 GiB, 12 vCPU, `vm.max_map_count` = 262144).

Upstream's C demo used AVX2. [`pte_mmu_demo.c`](pte_mmu_demo.c) is ported to a portable C BF16 GEMV that compiles on arm64 and x86-64.

## Reproduce (exact commands)

**Quickest path:** the trained adapters are in `adapters/`, so you can skip training. Run steps 1, 2 and 4.

**To retrain:** `run_experiments.sh` and `run_sweep_extra.sh` skip any run whose result JSON already exists, and this repo ships mine. Clear them first with `rm -r results/sql_json results/style_math`.

Prerequisites: [uv](https://docs.astral.sh/uv/), Docker (Docker Desktop, OrbStack, colima, or native Linux), about 4 GB of disk.

```bash
# 1. host Python env (macOS: MPS is used automatically; Linux/CPU works too, just slower)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. model (revision used: c1899de289a04d12100db370d81485cdf75e47ca) + read-only backing file
.venv/bin/hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir models/Qwen3-0.6B
chmod 444 models/Qwen3-0.6B/model.safetensors
.venv/bin/python extract_backing.py          # -> backing/weights.bin (0444, 8 x 6 MiB) + backing_meta.json
.venv/bin/python integrity.py snapshot before # SHA-256 of model.safetensors and weights.bin

# 3. train + evaluate base / PTE (swap G32, swap G16, remap) / random PTE / LoRA r8, both tasks (~30 min on M4 Pro)
./run_experiments.sh
./run_sweep_extra.sh                          # LoRA lr sweep (2e-4..5e-3) + PTE swap G16 with stronger KL (~20 min)

# 4. Linux (4-KiB pages): start Docker, check the page size, then run the whole MMU proof (~35 min, mostly CPU eval)
docker build -t pte-linux:latest linux
docker run --rm pte-linux:latest getconf PAGE_SIZE   # must print 4096 (run_linux.sh aborts otherwise)
./linux/docker_run.sh                                 # C proof, 2 live 8-layer MMU runs with eval, 3-process demo
docker run --rm -v "$PWD":/work -v "$PWD/backing":/work/backing:ro -v "$PWD/models":/work/models:ro \
  -w /work pte-linux:latest bash linux/c_demo_repeats.sh

# 5. integrity + tables
.venv/bin/python integrity.py snapshot after
.venv/bin/python integrity.py compare before after   # exits 1 if any byte changed
.venv/bin/python summarize.py                         # -> results/summary.md, results/summary.json
```

The container gets `models/` and `backing/` as **read-only bind mounts**. A single run looks like `.venv/bin/python train_eval.py --model_path models/Qwen3-0.6B --task sql_json --method pte --mode swap --group_size 16 --export_pte adapters/x.pte --out_json results/x.json`.

## Results: quality

Settings:
- 200 steps × grad-accum 4 (800 training examples drawn from 320), batch 1, BF16, on MPS.
- Test NLL is over all 64 held-out items. Generation is greedy on the first 24 held-out items (upstream default).
- General PPL is on 24 held-out general-text passages.
- "% of LoRA gain" = (NLL_base − NLL) / (NLL_base − NLL_bestLoRA). The denominator is the best LoRA learning rate by test NLL, which is the conservative choice for PTE.
- The full tables, with every LoRA learning rate, are in [`results/summary.md`](results/summary.md). Raw per-run JSON (args, timings, per-layer SHA-256, samples) is in `results/<task>/`.

### SQL → JSON (`sql_json`)

| Method | Entries | Adapter | Test NLL | % of LoRA gain | Valid JSON | Schema OK | Exact | Gen PPL (Δ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Qwen3-0.6B | – | 0 B | 1.7694 | 0% | 0% | 0% | 0% | 7.152 |
| Random PTE swaps (G=32) | 384 | 3,104 B | 1.7529 | 1.0% | 0% | 0% | 0% | 8.043 (+12.4%) |
| Random PTE remaps | 4,092 | 32,768 B | 2.7462 | −56.3% | 0% | 0% | 0% | 26.32 (+268%) |
| PTE swap G=32 (repo defaults) | 384 | 3,104 B | 0.0768 | 97.6% | 91.7% | 91.7% | 33.3% | 8.252 (+15.4%) |
| **PTE swap G=16** | **767** | **6,168 B** | **0.0561** | **98.7%** | **100%** | **100%** | **45.8%** | 8.669 (+21.2%) |
| PTE swap G=16, KL ×3.3 every step | 765 | 6,152 B | 0.0712 | 97.9% | 100% | 100% | 54.2% | 8.611 (+20.4%) |
| PTE remap G=32 (budget 4,092) | 4,092 | 32,768 B | 0.0822 | 97.2% | 100% | 100% | 58.3% | 9.936 (+38.9%) |
| LoRA r=8, lr 5e-4 (best exact) | 262k params | 524,288 B | 0.0363 | 99.9% | 100% | 87.5% | 83.3% | 7.458 (+4.3%) |
| LoRA r=8, lr 1e-3 (best NLL) | 262k params | 524,288 B | 0.0343 | 100% | 100% | 100% | 70.8% | 7.827 (+9.4%) |

### Style-Math (`style_math`)

| Method | Entries | Adapter | Test NLL | % of LoRA gain | All 4 tags | Exact | Gen PPL (Δ) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base Qwen3-0.6B | – | 0 B | 1.1679 | 0% | 0% | 0% | 7.152 |
| Random PTE swaps (G=32) | 384 | 3,104 B | 1.2004 | −2.8% | 0% | 0% | 8.043 (+12.4%) |
| Random PTE remaps | 4,092 | 32,768 B | 1.8884 | −61.7% | 0% | 0% | 26.32 (+268%) |
| PTE swap G=32 (repo defaults) | 384 | 3,104 B | 0.0797 | 93.2% | 100% | 62.5% | 8.361 (+16.9%) |
| **PTE swap G=16** | **766** | **6,160 B** | **0.0363** | **96.9%** | **100%** | **79.2%** | 9.087 (+27.1%) |
| PTE swap G=16, KL ×3.3 every step | 766 | 6,160 B | 0.0593 | 95.0% | 95.8% | 45.8% | 8.627 (+20.6%) |
| PTE remap G=32 (budget 4,092) | 4,092 | 32,768 B | 0.0766 | 93.5% | 100% | 62.5% | 10.152 (+41.9%) |
| LoRA r=8, lr 2e-4 (lowest drift) | 262k params | 524,288 B | 0.0018 | 99.9% | 100% | 100% | 7.263 (+1.6%) |
| LoRA r=8, lr 1e-3 (best NLL) | 262k params | 524,288 B | 0.0003 | 100% | 100% | 100% | 7.766 (+8.6%) |

Training wall-clock on MPS: about 66–88 s per PTE run and about 52–61 s per LoRA run. Each run's total time including evaluation is 2–3 minutes.

**How to read these numbers.**
- "% of LoRA NLL gain" saturates near zero NLL. Even a badly over-trained LoRA (lr 5e-3, +49% / +103% PPL drift) scores ≥ 99%. Exact match, absolute NLL and PPL drift separate the methods better.
- On those, PTE is clearly behind a tuned LoRA at 0.6B. Exact match is 45.8% vs 70.8–83.3% (SQL) and 79.2% vs 100% (Math). Math NLL is about 100× higher (0.036 vs 0.0003). PPL drift is 2–3× larger.
- The learned page swaps are still unmistakably doing the task, at 1/85 of the size: valid output format goes 0% → 100%. Random swaps of the same size do nothing useful.
- The gains come from the learned permutation, not from disturbing the weights. Random remaps at 32 KiB hurt badly (+268% PPL). Random swaps add +12% drift and no task gain.

## Results: Linux MMU proof (Docker Desktop VM, `PAGE_SIZE` = 4096)

Raw JSON is in `results/linux/`. Torch runs on CPU with 8 threads inside the container.

**Live 8-layer Qwen3-0.6B** ([`live_mmu_generate.py`](live_mmu_generate.py)). Adapter A = SQL, B = Math. Each row is one full run.

| | swap G=16 (6 KiB adapters) | remap G=32 (32 KiB adapters) |
|---|---:|---:|
| MMU page remaps: A / B | 1,534 / 1,532 | 4,092 / 4,092 |
| MMU-visible bytes == explicit memcpy permutation (48 MiB) | ✅ / ✅ | ✅ / ✅ |
| Logits: MMU vs memcpy-copy weights | bit-identical | bit-identical |
| Logits: MMU vs training-time simulation (`PTEGateLinear`) | bit-identical (max diff 0.0) | bit-identical (max diff 0.0) |
| Logits: adapter vs base (max abs diff) | 11.1 / 16.9 | 10.6 / 12.5 |
| First attach (reset + remap, incl. reading the `.pte`) | 3.50 ms / 6.64 ms | 7.79 ms / 14.1 ms |
| **Hot-switch A→B**, median (p90), n=50 | **2.74 ms (2.96)** | 7.24 ms (7.71) |
| Hot-switch B→A, median | 2.70 ms | 7.14 ms |
| A→base (one `mmap` call), median | 0.50 ms | 1.27 ms |
| base→A, median | 2.22 ms | 5.75 ms |
| First forward after a switch vs warm forward (3 prompts) | 410 vs 404 ms | 607 vs 552 ms |
| Restore base: logits and bytes bit-exact | ✅ (2.49 ms) | ✅ (3.84 ms) |
| VMAs mapping `weights.bin` | 1 (base) → ~2,900 | 1 → ~6,700 |
| **Task eval through the real MMU path**: A test NLL / exact | 0.0551 / 45.8% | 0.0818 / 58.3% |
| **Task eval through the real MMU path**: B test NLL / exact | 0.0368 / 79.2% | 0.0770 / 58.3% |
| SHA-256 `weights.bin` / `model.safetensors` before == after | ✅ / ✅ | ✅ / ✅ |

Exact-match through the MMU path equals the simulated, MPS-evaluated numbers. The NLL differs only in the third decimal (CPU vs MPS kernels).

**3 live OS processes, 3 different fine-tunes, one copy of the weights** ([`mmu_multiproc.py`](mmu_multiproc.py), `/proc/<pid>/smaps` filtered to the VMAs of `weights.bin`, all measured while the 3 processes are alive):

| Process | Adapter | Remaps (attach) | VMAs of `weights.bin` | Rss | Pss | Shared_Clean | Private_Dirty |
|---|---|---:|---:|---:|---:|---:|---:|
| parent | Base | – | 1 | 49,152 kB | 16,383 kB | 49,152 kB | **0 kB** |
| child A | SQL swap G=16 | 1,534 (7.1 ms) | 2,871 | 49,152 kB | 15,032 kB | 49,152 kB | **0 kB** |
| child B | Math swap G=16 | 1,532 (7.1 ms) | 2,884 | 49,152 kB | 15,002 kB | 49,152 kB | **0 kB** |

- The three processes generate different text for the same prompt: Base writes plain SQL, A writes the JSON envelope, B writes a JSON list.
- Physical memory for the adapted weights is 48 MiB in total, not 3 × 48 MiB.
- Each process also maps all of `model.safetensors` (1,468,060 kB `Shared_Clean`, 0 `Private_Dirty`), because transformers 5 keeps BF16 safetensors mmap'd. So in practice the whole frozen model is shared through the page cache. Each process's private memory is about 0.6 GB: activations, torch runtime, and tensors transformers materialises.
- The Pss column adds up to about 45 MiB rather than exactly 48 MiB. The kernel's Pss accounting for large page-cache folios is approximate; Rss, Shared_Clean and Private_Dirty are exact.
- The children are `fork()`ed **before** torch starts any threads, and each loads its own model handle. My first attempt forked after loading, and the children deadlocked in torch's OpenMP pool.

**Native C proof** ([`pte_mmu_demo.c`](pte_mmu_demo.c), layer slot 0 = layer 9, 6 MiB, 1,536 pages):
- 192 remaps per adapter.
- 0 bitwise mismatches vs explicit memcpy on both adapters, in all 5 repeats.
- Single-layer hot-switch A→base→B: 0.33–0.37 ms.
- SHA-256 unchanged. The 3-process `smaps_rollup` shows `Private_Dirty` 32–36 kB per process.

GEMV medians (8 threads, median of 5 runs): MMU A 0.0345 ms, memcpy-copy A 0.0339 ms, MMU B 0.0344 ms, copy B 0.0347 ms. So a remapped mapping costs the same as a private contiguous copy. The "base" mapping consistently timed slower (0.038–0.058 ms). That is unexplained, probably a benchmark artifact on a cache-resident 35 µs kernel, and is **not** claimed as a speed-up.

## Integrity

| File | SHA-256 before | after |
|---|---|---|
| `models/Qwen3-0.6B/model.safetensors` (1,503,300,328 B, 0444) | `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` | identical |
| `backing/weights.bin` (50,331,648 B, 0444) | `667f8bf7aa775e91e4f072ec83b8d2c029e21a20f675155ac631475b907505b1` | identical |

Every training and eval run also asserts that the SHA-256 of each adapted in-memory `gate_proj` tensor is the same before and after (`gate_proj_sha256_before` / `_after` in each JSON). The live MMU runs and the C demo re-hash the files inside the container. See `results/integrity_{before,after}.json` and `results/backing_meta.json`.

## Comparison with the upstream claims

| | Upstream Qwen3-8B (README) | Upstream 0.6B (their `metrics.json`, hyper-params not published) | This repro, 0.6B |
|---|---|---|---|
| Adapter | 18–23 KiB swap | 5.57 KiB swap (709 pairs) | 6.02 KiB swap (767 / 766 pairs) |
| % of LoRA NLL gain | 99.3% / 99.7% | 84.9% (SQL) | 98.7% (SQL) / 96.9% (Math) vs a tuned LoRA |
| Exact match | 83.3% / 95.8% | 0% (SQL) | 45.8% (SQL) / 79.2% (Math) |
| Gen PPL drift | +0.7% / +0.6% | +10.8% | +21% / +27% |
| Random swaps | ≈0% gain | −20.9% | ≈0% gain (+1.0% / −2.8%) |
| Hot-switch | 38 ms (8B, 4,606 remaps) | – | 2.7 ms (1,532 remaps), 7.2 ms (4,092) |
| Weight bytes changed | 0 | 0 | 0 (SHA-256 verified) |

The mechanism reproduces fully: bit-exact MMU application, zero-copy sharing, millisecond switching, and no weight changes. The 8B quality claim ("≈ LoRA, +0.7% drift") does **not** carry over to 0.6B. NLL recovery looks similar, but exact match and general-text drift are clearly worse than LoRA.

## Honest limitations

- **Capacity is tiny and fixed by the grouping.** Swap mode allows at most one swap per group. That is 8 layers × 48 groups = 384 swaps with G=32, or 768 with G=16. In every run the optimiser used essentially all of them (`raw_active_edits` equals the group count), and the budget penalty never bound. More capacity means smaller groups or more layers.
- **General-text drift is large at 0.6B.** It is +15–27% for swap and +39–42% for remap. Raising the KL weight 3.3× and applying it every step barely helped (+20%) and cost task accuracy. LoRA with a sensible learning rate drifts +1.6–9%.
- **Hyper-parameters are mostly the repo defaults** (lr 0.08, 200 steps, τ 1 → 0.25, λ_KL 0.15). Only G, mode and the KL weight were varied. LoRA got a 5-point learning-rate sweep. That sweep was chosen on the test set, which is generous to LoRA, the conservative direction for the "% of LoRA gain" metric. With only 64 test items and 24 generation items, one generation item is ±4.2 points of exact match.
- **Small data.** There are 320 training items per task, plus 64 test items with templated prompts (upstream's `data/`). Single seed (42) per configuration; no error bars.
- **The OS proof ran in a VM.** Docker Desktop's linuxkit arm64 kernel has 4-KiB pages. Absolute latencies (switch, forward) are for that VM on an M4 Pro, while MPS training was not running. They are not bare-metal Linux numbers. The 4-KiB remap cannot run natively on Apple Silicon macOS (see the probe above).
- **The switch is lazy.** `mmap` only edits page tables, and pages fault in on first touch. The first forward after a switch was measured at +1.5% (swap) and +10% (remap) over a warm forward. Each remapped page becomes its own VMA (about 2,900 or 6,700 here). Large adapters need `vm.max_map_count` headroom (65,530 by default on many distros).
- **CPU-RAM only.** GPU page granularity (CUDA VMM 2 MiB, per upstream) is far too coarse for this. On CPU, the forward pass is the normal BF16 GEMM with no extra FLOPs.
- **Measurement artefacts.** The C demo's "base" GEMV timing anomaly is unexplained (see above). The Pss totals are approximate for large folios.

## Files

| File | What |
|---|---|
| `pte_module.py` | Upstream differentiable page swap/remap module, plus `.pte` reader, `.pte` → module loader, and explicit-memcpy reference. |
| `train_eval.py` | Upstream harness, plus MPS/CPU device selection, exportable random control, `eval_pte`, LoRA saving, SHA and timing fields. |
| `extract_backing.py` | 0.6B backing extractor. Asserts `[3072, 1024]`, 6,291,456 B per layer, divisible by 4096. Writes 0444. |
| `integrity.py` | SHA-256 snapshot and compare for `model.safetensors` and `weights.bin`. |
| `libpte_mmu.c` | Upstream ctypes MMU helper, unchanged. |
| `pte_mmu_demo.c` | Portable (arm64/x86-64) port of the upstream C proof, plus layer-slot offsets and interleaved timing. |
| `mmu_runtime.py`, `live_mmu_generate.py`, `mmu_multiproc.py` | Linux live runner, bitwise checks, switch latency, 3-process demo. |
| `linux/Dockerfile`, `linux/docker_run.sh`, `linux/run_linux.sh`, `linux/c_demo_repeats.sh` | Container image and Linux pipeline. |
| `run_experiments.sh`, `run_sweep_extra.sh`, `summarize.py` | Experiment drivers and result tables. |
| `tools/macos_page_probe.c` | Shows 4-KiB `MAP_FIXED` is rejected on macOS (16-KiB pages). |
| `adapters/*.pte` (+ `.pte.json`) | All trained and random adapters. LoRA `.pt` files are git-ignored. |
| `data/`, `build_datasets.py` | Upstream datasets, unchanged. |
| `results/` | Every run's JSON, Linux proofs, integrity snapshots, `summary.md`. |
| `tools/make_figures.py` | Draws the two figures above from the adapters and result JSONs (needs matplotlib). |
| `LICENSE` | MIT, with the original copyright notice kept. |

## License

MIT. Original code © 2026 alesha-pro, taken from upstream commit `063d4e4`. Changes © 2026 Shubham Rasal. See [LICENSE](LICENSE). Model weights are not included; they come from [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B).

#!/usr/bin/env python3
"""Live Qwen3-0.6B inference where the 8 adapted gate_proj layers are backed ZERO-COPY by one read-only
mmap(PROT_READ, MAP_SHARED) of backing/weights.bin, and adapters are attached / hot-switched purely by
remapping 4-KiB pages with mmap(MAP_FIXED | MAP_SHARED, fd, src_page * 4096). Linux (4-KiB pages) only.

Adapted from alesha-pro/weird-silicon 02-pte-tuning/live_mmu_generate.py (MIT; 8B, AMD EPYC). Added checks:
  1. bytes visible through the remapped VA == explicit-memcpy page permutation (bitwise, all 48 MiB)
  2. logits(MMU) == logits(model whose weights are the explicit memcpy copy)       (bitwise)
  3. logits(MMU) vs logits(training-time simulated permutation, PTEGateLinear)    (bitwise / max diff)
  4. restore-to-base is bit-exact; SHA-256 of weights.bin and model.safetensors unchanged
  5. attach / hot-switch latency over many repetitions, first-forward-after-switch cost, VMA counts
  6. task metrics (test NLL, valid JSON / exact match) evaluated through the real MMU path
"""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from mmu_runtime import (BASE_DIR, LAYER_BYTES, PteMMU, backing_meta, count_vmas, file_sha256,
                         require_linux_4k, smaps_for_file, smaps_rollup)
from pte_module import apply_pte_file_to_wrapped, permute_pages_memcpy, read_pte_file, wrap_model_pte
from train_eval import eval_generation, eval_task_nll, load_task_data


def ms_stats(xs):
    xs = sorted(xs)
    return {"n": len(xs), "median_ms": round(statistics.median(xs), 4), "min_ms": round(xs[0], 4),
            "max_ms": round(xs[-1], 4), "p90_ms": round(xs[int(0.9 * (len(xs) - 1))], 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=str(BASE_DIR / "models" / "Qwen3-0.6B"))
    ap.add_argument("--backing", default=str(BASE_DIR / "backing" / "weights.bin"))
    ap.add_argument("--adapter_a", default=str(BASE_DIR / "adapters" / "sql_json_swap_g32.pte"))
    ap.add_argument("--adapter_b", default=str(BASE_DIR / "adapters" / "style_math_swap_g32.pte"))
    ap.add_argument("--task_a", default="sql_json")
    ap.add_argument("--task_b", default="style_math")
    ap.add_argument("--group_size", type=int, default=32, help="grouping used at training time (for the simulated check)")
    ap.add_argument("--switch_reps", type=int, default=50)
    ap.add_argument("--eval_gen_n", type=int, default=24)
    ap.add_argument("--no_eval", action="store_true", help="skip task-metric evaluation through the MMU path")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out_json", default=str(BASE_DIR / "results" / "linux" / "live_mmu.json"))
    args = ap.parse_args()

    page_size = require_linux_4k()
    if args.threads:
        torch.set_num_threads(args.threads)
    meta = backing_meta()
    layers = meta["layers"]
    backing = Path(args.backing)
    st_path = Path(args.model_path) / "model.safetensors"
    sha_backing_before = file_sha256(backing)
    sha_st_before = file_sha256(st_path)
    assert sha_backing_before == meta["backing_sha256"], "weights.bin differs from extract_backing.py output"
    print(f"page size {page_size} | weights.bin sha256 {sha_backing_before}", flush=True)

    mmu = PteMMU(backing)
    assert mmu.size == len(layers) * LAYER_BYTES
    base_bytes = mmu.snapshot_bytes()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16, local_files_only=True)
    model.eval()
    print(f"model loaded on CPU in {time.time() - t0:.1f}s, torch threads={torch.get_num_threads()}", flush=True)
    mmu.bind_model(model, layers)
    vmas_bound = count_vmas()
    print(f"8 gate_proj layers bound zero-copy to the PROT_READ MAP_SHARED mapping at 0x{mmu.va:x}", flush=True)

    ads = {"A": {"path": args.adapter_a, "task": args.task_a}, "B": {"path": args.adapter_b, "task": args.task_b}}
    for k, a in ads.items():
        info = read_pte_file(Path(a["path"]))
        a.update({"mode": info["mode"], "num_entries": info["num_entries"], "bytes": Path(a["path"]).stat().st_size,
                  "entries": info["entries"]})
        a["ref_bytes"] = bytes(permute_pages_memcpy(base_bytes, info["entries"], info["mode"]))

    sql_test = load_task_data("sql_json")[1]
    math_test = load_task_data("style_math")[1]
    probes = [
        {"id": "sql_unseen", "prompt": sql_test[0]["prompt"]},
        {"id": "math_unseen", "prompt": math_test[0]["prompt"]},
        {"id": "neutral", "prompt": "Task: Write one sentence about the ocean.\nResponse:\n"},
    ]
    probe_ids = [torch.tensor([tok.encode(p["prompt"], add_special_tokens=False)]) for p in probes]

    @torch.no_grad()
    def logits_all():
        return [model(input_ids=x, use_cache=False).logits[0].float().clone() for x in probe_ids]

    @torch.no_grad()
    def generate_all():
        out = {}
        for p, x in zip(probes, probe_ids):
            g = model.generate(x, max_new_tokens=args.max_new_tokens, do_sample=False,
                               pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
            out[p["id"]] = tok.decode(g[0, x.shape[1]:], skip_special_tokens=True).strip()
        return out

    def maxdiff(a, b):
        return max(float((x - y).abs().max()) for x, y in zip(a, b))

    def same(a, b):
        return all(torch.equal(x, y) for x, y in zip(a, b))

    res = {"page_size": page_size, "torch": torch.__version__, "threads": torch.get_num_threads(),
           "layers": layers, "backing_bytes": mmu.size, "vmas_after_bind": vmas_bound, "adapters": {}}

    # ---------------- BASE ----------------
    logits_base = logits_all()
    gens = {"base": generate_all()}
    for k, v in gens["base"].items():
        print(f"[BASE | {k}] {v[:160]!r}", flush=True)

    # ---------------- per adapter: attach, bitwise checks, simulated check, MMU-path eval ----------------
    logits_ad = {}
    for k, a in ads.items():
        t = time.perf_counter()
        n_remaps = mmu.apply(a["path"])
        attach_ms = (time.perf_counter() - t) * 1e3
        vmas = count_vmas()
        live = mmu.snapshot_bytes()
        bytes_ok = live == a["ref_bytes"]
        pages_changed = sum(1 for p in range(mmu.size // 4096)
                            if live[p * 4096:(p + 1) * 4096] != base_bytes[p * 4096:(p + 1) * 4096])
        tf = time.perf_counter()
        lg_mmu = logits_all()
        first_fwd_ms = (time.perf_counter() - tf) * 1e3
        tf = time.perf_counter()
        lg_mmu2 = logits_all()
        second_fwd_ms = (time.perf_counter() - tf) * 1e3
        assert same(lg_mmu, lg_mmu2)
        logits_ad[k] = lg_mmu
        gens[f"adapter_{k}_{a['task']}"] = generate_all()
        for pid, v in gens[f"adapter_{k}_{a['task']}"].items():
            print(f"[{k}:{a['task']} | {pid}] {v[:160]!r}", flush=True)

        # (2) explicit memcpy copy of the permuted weights, bound as ordinary torch tensors
        saved = {idx: model.model.layers[idx].mlp.gate_proj.weight for idx in layers}
        ref = bytearray(a["ref_bytes"])
        for slot, idx in enumerate(layers):
            w = torch.frombuffer(ref, dtype=torch.bfloat16, offset=slot * LAYER_BYTES,
                                 count=LAYER_BYTES // 2).view(3072, 1024)
            model.model.layers[idx].mlp.gate_proj.weight = nn.Parameter(w, requires_grad=False)
        lg_copy = logits_all()
        for idx in layers:
            model.model.layers[idx].mlp.gate_proj.weight = saved[idx]

        # (3) training-time simulation: base weights + PTEGateLinear output-page permutation
        mmu.reset()
        orig_mods = {idx: model.model.layers[idx].mlp.gate_proj for idx in layers}
        wrapped = wrap_model_pte(model, layers, mode=a["mode"], group_size=args.group_size)
        apply_pte_file_to_wrapped(Path(a["path"]), wrapped, layers)
        for m in wrapped.values():
            m.hard_eval = True
        model.eval()
        lg_sim = logits_all()
        for idx in layers:
            model.model.layers[idx].mlp.gate_proj = orig_mods[idx]
        mmu.apply(a["path"])  # back to the adapter for the MMU-path task eval

        ent = {
            "path": a["path"], "task": a["task"], "mode": a["mode"], "num_entries": a["num_entries"],
            "file_bytes": a["bytes"], "file_kib": round(a["bytes"] / 1024, 3),
            "mmu_page_remaps": n_remaps, "pages_differing_from_base": pages_changed,
            "attach_ms_first": round(attach_ms, 4), "vmas_after_attach": vmas,
            "first_forward_after_attach_ms": round(first_fwd_ms, 2), "second_forward_ms": round(second_fwd_ms, 2),
            "bytes_equal_explicit_memcpy": bytes_ok,
            "logits_mmu_vs_memcpy_bitwise_equal": same(lg_mmu, lg_copy),
            "logits_mmu_vs_memcpy_max_abs_diff": maxdiff(lg_mmu, lg_copy),
            "logits_mmu_vs_simulated_bitwise_equal": same(lg_mmu, lg_sim),
            "logits_mmu_vs_simulated_max_abs_diff": maxdiff(lg_mmu, lg_sim),
            "logits_vs_base_max_abs_diff": maxdiff(lg_mmu, logits_base),
        }
        print(json.dumps(ent, indent=1), flush=True)
        assert bytes_ok, "MMU-visible bytes differ from the explicit memcpy permutation!"

        if not args.no_eval:
            te = time.time()
            test = load_task_data(a["task"])[1]
            nll = eval_task_nll(model, tok, test, torch.device("cpu"))
            g = eval_generation(model, tok, test, a["task"], torch.device("cpu"), n_eval=args.eval_gen_n)
            ent["mmu_eval"] = {"test_nll": round(nll, 5), "test_ppl": round(math.exp(nll), 4),
                               "format_valid_rate": g["format_valid_rate"], "schema_ok_rate": g["schema_ok_rate"],
                               "exact_match_rate": g["exact_match_rate"], "n_eval": g["n_eval"],
                               "seconds": round(time.time() - te, 1), "samples": g["samples"][:2]}
            print(f"[{k}] MMU-path eval: {ent['mmu_eval']['test_nll']=} {g['exact_match_rate']=}", flush=True)
        res["adapters"][k] = ent

    # ---------------- hot-switch latency ----------------
    mmu.apply(ads["A"]["path"])
    sw = {"A->B": [], "B->A": [], "A->base": [], "base->A": []}
    for _ in range(args.switch_reps):
        t = time.perf_counter(); mmu.apply(ads["B"]["path"]); sw["A->B"].append((time.perf_counter() - t) * 1e3)
        t = time.perf_counter(); mmu.apply(ads["A"]["path"]); sw["B->A"].append((time.perf_counter() - t) * 1e3)
        t = time.perf_counter(); mmu.reset(); sw["A->base"].append((time.perf_counter() - t) * 1e3)
        t = time.perf_counter(); mmu.apply(ads["A"]["path"]); sw["base->A"].append((time.perf_counter() - t) * 1e3)
    res["switch_latency"] = {k: ms_stats(v) for k, v in sw.items()}
    # cost of the lazy page faults that follow a switch (first forward vs warm forward)
    mmu.apply(ads["B"]["path"])
    t = time.perf_counter(); lg_b_again = logits_all(); first = (time.perf_counter() - t) * 1e3
    t = time.perf_counter(); logits_all(); warm = (time.perf_counter() - t) * 1e3
    res["after_switch_forward_ms"] = {"first": round(first, 2), "warm": round(warm, 2),
                                      "note": "3 probe prompts; switch itself only edits page tables, pages fault in lazily"}
    res["hot_switch_reproducible_bitwise"] = same(lg_b_again, logits_ad["B"])
    print(json.dumps(res["switch_latency"], indent=1), flush=True)

    # ---------------- restore base ----------------
    t = time.perf_counter(); mmu.reset(); restore_ms = (time.perf_counter() - t) * 1e3
    lg_restored = logits_all()
    res["restore_base_ms"] = round(restore_ms, 4)
    res["restore_base_bitwise_equal"] = same(lg_restored, logits_base)
    res["restore_base_max_abs_diff"] = maxdiff(lg_restored, logits_base)
    res["restore_base_bytes_equal"] = mmu.snapshot_bytes() == base_bytes
    res["vmas_after_restore"] = count_vmas()
    res["smaps_rollup_kB"] = smaps_rollup()
    res["smaps_backing_kB"] = smaps_for_file(backing)
    res["generations"] = gens
    res["probes"] = probes
    assert res["restore_base_bitwise_equal"] and res["restore_base_bytes_equal"]

    mmu.close(model, layers)
    sha_backing_after = file_sha256(backing)
    sha_st_after = file_sha256(st_path)
    res["sha256"] = {
        "weights.bin": {"before": sha_backing_before, "after": sha_backing_after,
                        "unchanged": sha_backing_before == sha_backing_after},
        "model.safetensors": {"before": sha_st_before, "after": sha_st_after, "unchanged": sha_st_before == sha_st_after},
    }
    assert sha_backing_before == sha_backing_after and sha_st_before == sha_st_after
    for a in ads.values():
        a.pop("ref_bytes", None)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n")
    print(f"restore base {restore_ms:.3f} ms, bitwise={res['restore_base_bitwise_equal']} | sha unchanged | saved {args.out_json}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""3 live OS processes, 3 different "fine-tunes", ONE frozen copy of the gate_proj weights in RAM.

The parent fork()s two children first (forking after torch has started its OpenMP pool deadlocks the
children, observed on the first attempt), then every process independently loads Qwen3-0.6B, mmaps
backing/weights.bin read-only (PROT_READ, MAP_SHARED) and binds the 8 adapted gate_proj layers zero-copy:
    parent  -> Base           (mapping untouched)
    child A -> adapter A      (its own page tables remapped with mmap MAP_FIXED)
    child B -> adapter B
Each process generates on the same prompt, then all three stay alive while the parent reads
/proc/<pid>/smaps (VMAs of weights.bin only) and /proc/<pid>/smaps_rollup for every process.
The 3 processes share the gate_proj weights through the page cache of one file; the *rest* of the model
is loaded separately by each process in this demo. Linux (4-KiB pages) only.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mmu_runtime import (BASE_DIR, PteMMU, backing_meta, count_vmas, file_sha256, require_linux_4k,
                         smaps_for_file, smaps_rollup)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=str(BASE_DIR / "models" / "Qwen3-0.6B"))
    ap.add_argument("--backing", default=str(BASE_DIR / "backing" / "weights.bin"))
    ap.add_argument("--adapter_a", default=str(BASE_DIR / "adapters" / "sql_json_swap_g32.pte"))
    ap.add_argument("--adapter_b", default=str(BASE_DIR / "adapters" / "style_math_swap_g32.pte"))
    ap.add_argument("--threads", type=int, default=4, help="torch threads per process")
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--out_json", default=str(BASE_DIR / "results" / "linux" / "multiproc.json"))
    args = ap.parse_args()

    require_linux_4k()
    layers = backing_meta()["layers"]
    backing = Path(args.backing)
    sha_before = file_sha256(backing)
    prompt = "Task: Find average total_due grouped by plan in invoices, returning the top 15.\nResponse:\n"

    def load():
        torch.set_num_threads(args.threads)
        tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16, local_files_only=True)
        model.eval()
        mmu = PteMMU(backing)
        mmu.bind_model(model, layers)
        ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)])
        return tok, model, mmu, ids

    roles = {"base": None, "A": args.adapter_a, "B": args.adapter_b}
    pipes = {}
    pids = {"base": os.getpid()}
    for role in ("A", "B"):
        r_ready, w_ready = os.pipe()
        r_go, w_go = os.pipe()
        pid = os.fork()
        if pid == 0:  # ---------------- child ----------------
            try:
                os.close(r_ready); os.close(w_go)
                tok, model, mmu, ids = load()
                t = time.perf_counter()
                n = mmu.apply(roles[role])
                attach_ms = (time.perf_counter() - t) * 1e3
                with torch.no_grad():
                    g = model.generate(ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                                       pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
                text = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
                msg = json.dumps({"role": role, "pid": os.getpid(), "adapter": roles[role], "remaps": n,
                                  "attach_ms": round(attach_ms, 4), "vmas": count_vmas(), "generation": text})
                os.write(w_ready, (msg + "\n").encode())
                os.read(r_go, 1)  # stay alive until the parent has measured everybody
            finally:
                os._exit(0)
        os.close(w_ready); os.close(r_go)
        pids[role] = pid
        pipes[role] = (r_ready, w_go)

    # ---------------- parent = Base ----------------
    tok, model, mmu, ids = load()
    with torch.no_grad():
        g = model.generate(ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                           pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
    procs = {"base": {"role": "base", "pid": os.getpid(), "adapter": None, "vmas": count_vmas(),
                      "generation": tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()}}
    for role, (r_ready, _) in pipes.items():
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = os.read(r_ready, 65536)
            if not chunk:
                raise SystemExit(f"child {role} died")
            buf += chunk
        procs[role] = json.loads(buf)

    # all 3 processes are alive here, each with its own adapter mapped: measure
    for role, pid in pids.items():
        procs[role]["smaps_backing_kB"] = smaps_for_file(backing, pid)
        procs[role]["smaps_model_safetensors_kB"] = smaps_for_file(Path(args.model_path) / "model.safetensors", pid)
        procs[role]["smaps_rollup_kB"] = smaps_rollup(pid)
    for role, (_, w_go) in pipes.items():
        os.write(w_go, b"1")
    for role in ("A", "B"):
        os.waitpid(pids[role], 0)

    mmu.close(model, layers)
    sha_after = file_sha256(backing)
    res = {"backing": str(backing), "backing_bytes": backing.stat().st_size, "threads_per_process": args.threads,
           "prompt": prompt, "processes": procs,
           "sha256_weights_bin": {"before": sha_before, "after": sha_after, "unchanged": sha_before == sha_after},
           "note": "smaps_backing_kB / smaps_model_safetensors_kB sum only the VMAs mapping that file in that process"}
    assert sha_before == sha_after
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n")
    print(f"{'role':5s} {'pid':>6s} {'VMAs(bin)':>9s} {'Rss':>8s} {'Pss':>8s} {'Shared_Clean':>12s} {'Private_Dirty':>13s}  (backing-file VMAs, kB)")
    for role, p in procs.items():
        s = p["smaps_backing_kB"]
        print(f"{role:5s} {p['pid']:6d} {s['vmas']:9d} {s['Rss_kB']:8d} {s['Pss_kB']:8d} {s['Shared_Clean_kB']:12d} {s['Private_Dirty_kB']:13d}")
    for role, p in procs.items():
        s = p["smaps_model_safetensors_kB"]
        print(f"{role:5s} model.safetensors VMAs={s['vmas']} Rss={s['Rss_kB']} Shared_Clean={s['Shared_Clean_kB']} "
              f"Private_Dirty={s['Private_Dirty_kB']} | whole process: {p['smaps_rollup_kB']}")
    for role, p in procs.items():
        print(f"[{role}] {p['generation'][:140]!r}")
    print(f"weights.bin sha256 unchanged: {sha_before == sha_after}  -> {args.out_json}")


if __name__ == "__main__":
    sys.exit(main())

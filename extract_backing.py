#!/usr/bin/env python3
"""Extract the untouched BF16 gate_proj weights of the 8 adapted Qwen3-0.6B layers into ONE
page-aligned, read-only (0444) backing file: backing/weights.bin (8 x 6 MiB = 48 MiB).

Adapted from alesha-pro/weird-silicon 02-pte-tuning/extract_backing.py (MIT), which targeted Qwen3-8B.
Layer slot s of weights.bin = bytes [s * 6,291,456, (s+1) * 6,291,456) = gate_proj of LAYERS[s].
Global page index used in .pte files = s * 1536 + local_page.

Also writes backing/backing_meta.json with SHA-256 of weights.bin, of every layer and of model.safetensors.
"""
import argparse
import hashlib
import json
import os
import stat
from pathlib import Path

import torch
from safetensors import safe_open

BASE_DIR = Path(__file__).resolve().parent
SHAPE = (3072, 1024)                 # Qwen3-0.6B gate_proj [intermediate, hidden]
LAYER_BYTES = SHAPE[0] * SHAPE[1] * 2  # 6,291,456 B = 6 MiB = 1536 x 4-KiB pages
PAGE = 4096


def pick_layers(num_layers: int = 28, num_adapt: int = 8):
    # Same rule as train_eval.pick_layers(..., "upper_mid"), duplicated to keep this script import-light.
    # For 28 layers: start = 28 // 3 = 9, step = (26 - 9) // 7 = 2  ->  [9, 11, 13, 15, 17, 19, 21, 23]
    start = max(0, num_layers // 3)
    end = num_layers - 2
    step = max(1, (end - start) // max(1, num_adapt - 1))
    return [start + i * step for i in range(num_adapt)]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=str(BASE_DIR / "models" / "Qwen3-0.6B"))
    ap.add_argument("--out_dir", default=str(BASE_DIR / "backing"))
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((model_dir / "config.json").read_text())
    layers = pick_layers(cfg["num_hidden_layers"], 8)
    assert layers == [9, 11, 13, 15, 17, 19, 21, 23], layers
    assert LAYER_BYTES == 6_291_456 and LAYER_BYTES % PAGE == 0

    st_path = model_dir / "model.safetensors"
    st_sha = file_sha256(st_path)
    out = out_dir / "weights.bin"
    if out.exists():
        os.chmod(out, 0o644)
        out.unlink()

    h = hashlib.sha256()
    layer_hashes = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as sf, open(out, "wb") as f:
        for slot, idx in enumerate(layers):
            key = f"model.layers.{idx}.mlp.gate_proj.weight"
            t = sf.get_tensor(key).contiguous()
            assert t.dtype == torch.bfloat16 and tuple(t.shape) == SHAPE, (t.dtype, t.shape)
            raw = t.view(torch.uint8).numpy().tobytes()
            assert len(raw) == LAYER_BYTES and len(raw) % PAGE == 0
            layer_hashes[str(idx)] = hashlib.sha256(raw).hexdigest()
            f.write(raw)
            h.update(raw)
            print(f"slot {slot} = layer {idx}: {len(raw):,} B ({len(raw) // PAGE} pages) sha256={layer_hashes[str(idx)][:16]}...")

    os.chmod(out, 0o444)  # immutable at the filesystem-permission level too
    assert stat.S_IMODE(out.stat().st_mode) == 0o444
    assert file_sha256(st_path) == st_sha, "model.safetensors changed while reading it?!"

    meta = {
        "model_dir": str(model_dir),
        "model_safetensors_sha256": st_sha,
        "model_safetensors_bytes": st_path.stat().st_size,
        "layers": layers,
        "shape": list(SHAPE),
        "layer_bytes": LAYER_BYTES,
        "pages_per_layer": LAYER_BYTES // PAGE,
        "backing_file": "backing/weights.bin",
        "backing_bytes": out.stat().st_size,
        "backing_mode": oct(stat.S_IMODE(out.stat().st_mode)),
        "backing_sha256": h.hexdigest(),
        "layer_sha256": layer_hashes,
    }
    assert meta["backing_bytes"] == 8 * LAYER_BYTES
    (out_dir / "backing_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "layer_sha256"}, indent=2))


if __name__ == "__main__":
    main()

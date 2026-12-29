#!/usr/bin/env python3
"""Record / compare SHA-256 of the immutable artifacts (model.safetensors and backing/weights.bin).

  python integrity.py snapshot before     -> results/integrity_before.json
  ... fine-tune, evaluate, MMU runs ...
  python integrity.py snapshot after      -> results/integrity_after.json
  python integrity.py compare before after   (exit 1 if anything changed)
"""
import hashlib
import json
import stat
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
FILES = {
    "model.safetensors": BASE / "models" / "Qwen3-0.6B" / "model.safetensors",
    "weights.bin": BASE / "backing" / "weights.bin",
}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(tag: str):
    out = {"tag": tag, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    for name, p in FILES.items():
        st = p.stat()
        out[name] = {"sha256": sha(p), "bytes": st.st_size, "mode": oct(stat.S_IMODE(st.st_mode))}
    path = BASE / "results" / f"integrity_{tag}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def compare(a: str, b: str):
    A = json.loads((BASE / "results" / f"integrity_{a}.json").read_text())
    B = json.loads((BASE / "results" / f"integrity_{b}.json").read_text())
    ok = True
    for name in FILES:
        same = A[name]["sha256"] == B[name]["sha256"]
        ok &= same
        print(f"{name:18s} {A[name]['sha256']}  {'==' if same else '!='}  {B[name]['sha256']}  {'IDENTICAL' if same else 'CHANGED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if sys.argv[1] == "snapshot":
        snapshot(sys.argv[2])
    else:
        compare(sys.argv[2], sys.argv[3])

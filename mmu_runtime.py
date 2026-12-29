#!/usr/bin/env python3
"""Linux-only helpers: mmap the read-only backing file, bind gate_proj weights zero-copy onto it,
apply / reset .pte adapters through libpte_mmu.so (mmap MAP_FIXED|MAP_SHARED of 4-KiB file pages),
and read per-mapping memory accounting from /proc/<pid>/smaps.
"""
import ctypes
import hashlib
import json
import os
from pathlib import Path

import torch

BASE_DIR = Path(__file__).resolve().parent
PAGE = 4096
SHAPE = (3072, 1024)
LAYER_BYTES = SHAPE[0] * SHAPE[1] * 2


def require_linux_4k():
    ps = os.sysconf("SC_PAGE_SIZE")
    if not Path("/proc/self/smaps").exists() or ps != PAGE:
        raise SystemExit(f"Needs Linux with 4096-byte pages (got page size {ps}, /proc present="
                         f"{Path('/proc/self/smaps').exists()}). Run inside the container, see README.")
    return ps


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def backing_meta():
    return json.loads((BASE_DIR / "backing" / "backing_meta.json").read_text())


class PteMMU:
    """Thin ctypes wrapper over libpte_mmu.so (pte_open_ro / pte_mmap_base / pte_apply_file / pte_reset_base)."""

    def __init__(self, backing: Path, lib_path: Path = BASE_DIR / "build" / "libpte_mmu.so"):
        lib = ctypes.CDLL(str(lib_path))
        lib.pte_open_ro.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
        lib.pte_open_ro.restype = ctypes.c_int
        lib.pte_mmap_base.argtypes = [ctypes.c_int, ctypes.c_size_t]
        lib.pte_mmap_base.restype = ctypes.c_void_p
        lib.pte_reset_base.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        lib.pte_reset_base.restype = ctypes.c_int
        lib.pte_apply_file.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_char_p]
        lib.pte_apply_file.restype = ctypes.c_int
        lib.pte_munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.pte_close.argtypes = [ctypes.c_int]
        self.lib = lib
        self.backing = Path(backing)
        sz = ctypes.c_size_t(0)
        self.fd = lib.pte_open_ro(str(self.backing).encode(), ctypes.byref(sz))
        assert self.fd >= 0, f"open({backing}) failed"
        self.size = sz.value
        self.va = lib.pte_mmap_base(self.fd, self.size)
        assert self.va, "mmap failed"
        self._mvs = []

    def apply(self, pte_path) -> int:
        """Reset to base (1 mmap call over the whole range) then remap every entry of the .pte file."""
        n = self.lib.pte_apply_file(self.va, self.fd, self.size, str(pte_path).encode())
        assert n > 0, f"pte_apply_file({pte_path}) returned {n}"
        return n

    def reset(self):
        assert self.lib.pte_reset_base(self.va, self.fd, self.size) == 0

    def snapshot_bytes(self) -> bytes:
        """What the CPU currently sees through the (possibly remapped) virtual range."""
        return ctypes.string_at(self.va, self.size)

    def layer_view(self, slot: int) -> torch.Tensor:
        pyapi = ctypes.pythonapi.PyMemoryView_FromMemory
        pyapi.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int]
        pyapi.restype = ctypes.py_object
        addr = self.va + slot * LAYER_BYTES
        mv = pyapi(addr, LAYER_BYTES, 0x100)  # PyBUF_READ: read-only memoryview over the mapping
        self._mvs.append(mv)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "non-writable buffer": intended, the mapping is PROT_READ
            t = torch.frombuffer(mv, dtype=torch.bfloat16).view(*SHAPE)
        assert t.data_ptr() == addr, "not zero-copy"
        return t

    def bind_model(self, model, layers):
        """Point each adapted gate_proj.weight at its 6-MiB slice of the mapping (zero copy)."""
        for slot, idx in enumerate(layers):
            w = self.layer_view(slot)
            orig = model.model.layers[idx].mlp.gate_proj.weight.data
            assert torch.equal(orig, w), f"backing slice {slot} != model layer {idx}"
            model.model.layers[idx].mlp.gate_proj.weight = torch.nn.Parameter(w, requires_grad=False)

    def close(self, model=None, layers=()):
        if model is not None:
            for idx in layers:
                model.model.layers[idx].mlp.gate_proj.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)
        self._mvs.clear()
        self.lib.pte_munmap(self.va, self.size)
        self.lib.pte_close(self.fd)


def count_vmas(pid="self") -> int:
    return sum(1 for _ in open(f"/proc/{pid}/maps"))


SMAPS_KEYS = ("Rss", "Pss", "Shared_Clean", "Shared_Dirty", "Private_Clean", "Private_Dirty", "Anonymous")


def smaps_rollup(pid="self") -> dict:
    out = {}
    for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
        k = line.split(":")[0]
        if k in SMAPS_KEYS:
            out[k + "_kB"] = int(line.split()[1])
    return out


def smaps_for_file(path, pid="self") -> dict:
    """Sum smaps fields over every VMA that maps `path` (the backing file), plus the VMA count."""
    path = str(Path(path).resolve())
    tot = {k + "_kB": 0 for k in SMAPS_KEYS}
    vmas = 0
    cur = False
    for line in Path(f"/proc/{pid}/smaps").read_text().splitlines():
        first = line.split()[0] if line.split() else ""
        if "-" in first and ":" not in first:  # VMA header: "addr-addr perms off dev inode path"
            parts = line.split(None, 5)
            cur = len(parts) == 6 and parts[5].strip() == path
            vmas += int(cur)
        elif cur:
            k = line.split(":")[0]
            if k in SMAPS_KEYS:
                tot[k + "_kB"] += int(line.split()[1])
    tot["vmas"] = vmas
    return tot

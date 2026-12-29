#!/usr/bin/env python3
"""Draw the README figures from the committed adapters and result JSONs (needs numpy and matplotlib).

  python tools/make_figures.py   -> assets/page_map.png, assets/results.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LAYERS, PAGES = [9, 11, 13, 15, 17, 19, 21, 23], 1536
BLUE, GREY, INK, MUTED = "#2a78d6", "#a8a79f", "#1d1d1b", "#5f5e58"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
                     "text.color": INK, "axes.labelcolor": MUTED, "figure.facecolor": "white"})


def page_map():
    """Every page of the 8 adapted layers; blue = the SQL adapter moved it."""
    raw = (ROOT / "adapters/sql_json_swap_g16.pte").read_bytes()
    pairs = np.frombuffer(raw, dtype="<u4", offset=32).reshape(-1, 2)
    moved = np.zeros(len(LAYERS) * PAGES, bool)
    moved[pairs.ravel()] = True
    fig, axes = plt.subplots(4, 2, figsize=(10, 8.6))
    for slot, ax in enumerate(axes.T.ravel()):
        grid = moved[slot * PAGES:(slot + 1) * PAGES].reshape(24, 64)
        ax.pcolormesh(grid, cmap=matplotlib.colors.ListedColormap(["#e9e8e3", BLUE]), edgecolors="white", linewidth=.6)
        ax.invert_yaxis(); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"Layer {LAYERS[slot]}: {grid.sum()} of {PAGES:,} pages moved", loc="left", fontsize=10, color=MUTED)
    fig.suptitle(f"Every page the SQL fine-tune moves: {len(pairs)} swaps, a {len(raw):,}-byte file", x=.02, ha="left", fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, .97), h_pad=2)
    fig.savefig(ROOT / "assets/page_map.png", dpi=160)


def results():
    runs = [("Page swaps", "pte_swap_g16", BLUE), ("LoRA, lr 1e-3", "lora_r8_lr1e-3", GREY), ("LoRA, lr 5e-4", "lora_r8_lr5e-4", GREY)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 4.6))
    for row, (task, name) in enumerate((("sql_json", "SQL to JSON"), ("style_math", "Styled math"))):
        base = json.loads((ROOT / f"results/{task}/base.json").read_text())["general_ppl"]
        data = [json.loads((ROOT / f"results/{task}/{f}.json").read_text()) for _, f, _ in runs]
        find = lambda d, k: d[k] if k in d else next(v[k] for v in d.values() if isinstance(v, dict) and k in v)
        panels = [("Adapter size (KiB)", [d["adapter_bytes"] / 1024 for d in data], "{:.0f}"),
                  ("Exact match (%), higher is better", [100 * find(d, "exact_match_rate") for d in data], "{:.0f}%"),
                  ("Drift on general text (%), lower is better", [100 * (d["general_ppl"] / base - 1) for d in data], "+{:.0f}%")]
        for col, (title, values, fmt) in enumerate(panels):
            ax = axes[row, col]
            ax.barh(range(3), values, color=[c for *_, c in runs], height=.55)
            for i, v in enumerate(values):
                ax.text(v + max(values) * .02, i, fmt.format(v), va="center", fontsize=10, weight="bold")
            ax.set_xlim(0, max(values) * 1.2); ax.invert_yaxis(); ax.set_xticks([])
            ax.set_yticks(range(3), [n for n, *_ in runs] if col == 0 else [""] * 3)
            ax.tick_params(length=0, labelsize=10)
            ax.spines[["top", "right", "bottom"]].set_visible(False); ax.spines["left"].set_color("#c9c8c2")
            ax.set_title(title, loc="left", fontsize=10, color=MUTED)
        axes[row, 0].annotate(name, (0, 1), xytext=(-105, 22), textcoords="offset points", xycoords="axes fraction", fontsize=12, weight="bold")
    fig.tight_layout(h_pad=1.5)
    fig.savefig(ROOT / "assets/results.png", dpi=160)


page_map()
results()

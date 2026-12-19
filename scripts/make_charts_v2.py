#!/usr/bin/env python3
"""Regenerate the Qwen3-8B charts after the 2026-12-19 audit fixes."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

C = {"full": "#8c8c8c", "tq": "#e69138", "tq2": "#f6b26b", "tq3": "#b45f06", "sc_old": "#a4c2f4",
     "sc": "#6d9eeb", "hq": "#1c4587", "hq2": "#6fa8dc", "paper_tq": "#f6b26b", "paper_hq": "#6d9eeb"}

def bars(ax, items, title, log=True):
    xs = range(len(items))
    for i, (lab, v, col, hatch) in enumerate(items):
        ax.bar(i, v, color=col, hatch=hatch, edgecolor="white" if not hatch else col, linewidth=0.8)
        ax.text(i, v * 1.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(xs)); ax.set_xticklabels([it[0] for it in items], fontsize=7.5, rotation=30, ha="right")
    if log: ax.set_yscale("log")
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.25)

fig, axs = plt.subplots(1, 3, figsize=(17, 6.2))
two = [("FullKV", 8.6885, C["full"], None),
       ("TQ LS+reassign\nHaar (earlier)", 51.0153, C["tq"], None),
       ("TQ RMS\nHaar", 53.3470, C["tq2"], None),
       ("TQ RMS\nrand. Hadamard", 21.5490, C["tq3"], None),
       ("Scalar ctrl\nearlier (unmatched rot.)", 14.8628, C["sc_old"], "//"),
       ("Scalar ctrl\nmatched", 19.0286, C["sc"], None),
       ("HQ\nseed 0", 19.5290, C["hq"], None),
       ("HQ\nseed 10", 17.5006, C["hq2"], None),
       ("TQ\n(paper)", 18.114, C["paper_tq"], "///"),
       ("HQ\n(paper)", 18.836, C["paper_hq"], "///")]
three = [("FullKV", 8.6885, C["full"], None),
         ("TQ LS\n(earlier)", 9.7642, C["tq"], None),
         ("Scalar ctrl\nearlier", 9.0707, C["sc_old"], "//"),
         ("Scalar ctrl\nmatched", 9.1484, C["sc"], None),
         ("HQ\nK4/V2", 8.9876, C["hq"], None),
         ("TQ\n(paper)", 9.894, C["paper_tq"], "///"),
         ("HQ\n(paper)", 8.993, C["paper_hq"], "///")]
four = [("FullKV", 8.6885, C["full"], None),
        ("TQ LS\n(earlier)", 8.8215, C["tq"], None),
        ("Scalar ctrl\nearlier", 8.6972, C["sc_old"], "//"),
        ("HQ\nK5/V3", 8.6892, C["hq"], None),
        ("TQ\n(paper)", 8.948, C["paper_tq"], "///"),
        ("HQ\n(paper)", 8.673, C["paper_hq"], "///")]
for ax, items, t, fl in zip(axs, (two, three, four), ("2-bit average", "3-bit average", "4-bit average"), (8.6885, 8.6885, 8.6885)):
    bars(ax, items, t)
    ax.axhline(fl, color="#666666", ls="--", lw=0.9)
    ax.set_ylim(6.5, (140 if items is two else (11.5 if items is three else 10)))
axs[0].set_ylabel("WikiText-2 perplexity (log scale, lower is better)")
fig.suptitle("Qwen3-8B · WikiText-2 test (299,078 tokens, bf16, 2048/1024 windows)", x=0.01, ha="left", fontsize=14, weight="bold")
fig.text(0.01, 0.925, "Level-1 PyTorch reproduction on one NVIDIA L4, next to the paper's Table 1. Hatched bars = paper, or the earlier (pre-fix) controls. "
         "Dashed line = our FullKV (8.6885; paper 8.687).", fontsize=9, color="#444444")
fig.tight_layout(rect=(0, 0, 1, 0.91))
fig.savefig("assets/qwen3_8b_wikitext2_ppl.png", dpi=150)

fig, axs = plt.subplots(1, 3, figsize=(17, 6))
# panel 1: 0.6B 3-bit
labs = ["TQ", "Scalar HQ split", "HQ"]
a_ = [4072.23, 427.08, 381.21]; b_ = [168.30, 26.35, 25.72]
import numpy as np
x = np.arange(3); w = 0.38
cols = [C["tq"], C["sc"], C["hq"]]
for i in range(3):
    axs[0].bar(x[i]-w/2, a_[i], w, color=cols[i]); axs[0].bar(x[i]+w/2, b_[i], w, facecolor="white", edgecolor=cols[i], hatch="///")
    axs[0].text(x[i]-w/2, a_[i]*1.08, f"{a_[i]:,.0f}", ha="center", fontsize=8); axs[0].text(x[i]+w/2, b_[i]*1.08, f"{b_[i]:.2f}", ha="center", fontsize=8)
axs[0].axhline(21.4438, color="#666", ls="--", lw=0.9)
axs[0].set_yscale("log"); axs[0].set_xticks(x); axs[0].set_xticklabels(labs)
axs[0].set_title("Qwen3-0.6B, 3-bit\n(8,192 tokens, fp32, CPU)\nFullKV 21.44 (dashed)", fontsize=10)
axs[0].set_ylabel("perplexity (log scale)")
# panel 2: 8B 3-bit
a_ = [9.5616, 8.8664, 8.7134]; b_ = [8.7025, 8.5194, 8.5445]
for i in range(3):
    axs[1].bar(x[i]-w/2, a_[i], w, color=cols[i]); axs[1].bar(x[i]+w/2, b_[i], w, facecolor="white", edgecolor=cols[i], hatch="///")
    axs[1].text(x[i]-w/2, a_[i]*1.01, f"{a_[i]:.2f}", ha="center", fontsize=8); axs[1].text(x[i]+w/2, b_[i]*1.01, f"{b_[i]:.2f}", ha="center", fontsize=8)
axs[1].axhline(8.4381, color="#666", ls="--", lw=0.9)
axs[1].set_yscale("log"); axs[1].set_xticks(x); axs[1].set_xticklabels(labs); axs[1].set_ylim(6, 12)
axs[1].set_title("Qwen3-8B, 3-bit\n(32,768 tokens, bf16, L4)\nFullKV 8.44 (dashed)", fontsize=10)
axs[1].legend(handles=[Patch(facecolor="#999", label="all layers quantized"), Patch(facecolor="white", edgecolor="#999", hatch="///", label="layer 0 kept bf16/fp16")], fontsize=8, loc="upper right")
# panel 3: 8B 2-bit HQ layer diagnostic
labs3 = ["all layers\nquantized", "layer 2\nbf16", "layer 0\nbf16", "layers 0-1\nbf16", "layers 0-2\nbf16"]
vals = [18.7568, 17.2907, 10.6603, 10.5030, 10.4524]
for i, v in enumerate(vals):
    axs[2].bar(i, v, color=C["hq"] if i != 1 else C["hq2"])
    axs[2].text(i, v + 0.2, f"{v:.2f}", ha="center", fontsize=9)
axs[2].axhline(8.4381, color="#666", ls="--", lw=0.9)
axs[2].text(4.45, 8.55, "FullKV 8.44", ha="right", fontsize=8, color="#444")
axs[2].set_xticks(range(5)); axs[2].set_xticklabels(labs3, fontsize=8.5); axs[2].set_ylim(0, 22)
axs[2].set_title("Qwen3-8B, 2-bit HQ (K3/V1)\n(32,768 tokens, bf16, L4)\nlayers kept uncompressed", fontsize=10)
for ax in axs: ax.grid(axis="y", alpha=0.25)
fig.suptitle("Which layers matter when the KV cache is quantized", x=0.01, ha="left", fontsize=14, weight="bold")
fig.text(0.01, 0.92, "On Qwen3-0.6B, layer 0 dominates the low-bit damage. On Qwen3-8B the same change helps much less at 3 bits, but at 2 bits layer 0 (not layer 2) drives most of the damage.", fontsize=9, color="#444")
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig("assets/layer0_outlier_effect.png", dpi=150)
print("ok")

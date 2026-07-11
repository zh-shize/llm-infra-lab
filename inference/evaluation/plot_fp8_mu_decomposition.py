#!/usr/bin/env python3
"""plot_fp8_mu_decomposition.py — the fp8 μ result as a 3-bar decomposition.

The point of the figure: a naive `fp8 vs baseline` reads +13%, but decomposing against a
same-backend (FlashInfer) control shows the jump is the BACKEND swap (bf16 FLASH_ATTN ->
FlashInfer, +12.9%), not fp8 (FlashInfer bf16 -> fp8, +0.2% = a tie). See incident 0013.

Data: the three μ runs' `throughput_req_s` (closed-loop c=64, 2000/250). Those summary CSVs
(`mu_bf16`, `mu_bf16_fi`, `mu_fp8`) are the source; the measured values are inlined here so the
figure regenerates without them. In the repo, point BARS at the three summary CSVs instead.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (label, throughput_req_s, colour) — measured, closed-loop c=64, 2000/250
BARS = [
    ("bf16\nFLASH_ATTN\n(baseline)", 7.298, "#9aa0a6"),
    ("bf16\nFlashInfer\n(control)",   8.241, "#4c78a8"),
    ("fp8\nFlashInfer",               8.261, "#59a14f"),
]

def main(out="i-fp8-mu-decomposition.png"):
    labels = [b[0] for b in BARS]
    vals   = [b[1] for b in BARS]
    cols   = [b[2] for b in BARS]

    fig, ax = plt.subplots(figsize=(7, 4.6))
    x = range(len(BARS))
    ax.bar(x, vals, color=cols, width=0.62, zorder=3)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.06, f"{v:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    # annotate the two deltas: backend (bar1->2) is the real jump; fp8 (bar2->3) is a tie
    def delta(i, j, text, colour):
        y = max(vals[i], vals[j]) + 0.55
        ax.annotate("", xy=(j, y), xytext=(i, y),
                    arrowprops=dict(arrowstyle="<->", color=colour, lw=1.6))
        ax.text((i + j) / 2, y + 0.05, text, ha="center", va="bottom",
                fontsize=10.5, color=colour, fontweight="bold")
    delta(0, 1, "backend effect\n+12.9%", "#b44a3f")
    delta(1, 2, "fp8 effect\n+0.2% (tie)", "#59a14f")

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("throughput (req/s)  @ c=64, 2000/250")
    ax.set_ylim(0, 10.4)
    ax.set_title("fp8 KV cache on A100: the +13% is the backend, not fp8", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)

if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "i-fp8-mu-decomposition.png")

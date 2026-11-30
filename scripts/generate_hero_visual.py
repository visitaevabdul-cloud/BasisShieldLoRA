"""Generate high-resolution (300 DPI) GitHub Dark hero infographic for BasisShieldLoRA v2."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def main() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#c9d1d9",
            "text.color": "#c9d1d9",
            "xtick.color": "#8b949e",
            "ytick.color": "#8b949e",
            "font.family": "DejaVu Sans",
        }
    )

    fig = plt.figure(figsize=(17.0, 6.5), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.0, 1.05], wspace=0.33)

    fig.suptitle(
        "BasisShieldLoRA v2 — Weight-Bound Hash Chain, ShieldedRMSNorm & Active TAR",
        fontsize=15,
        fontweight="bold",
        color="#f0f6fc",
        y=0.97,
    )
    fig.text(
        0.5,
        0.915,
        "Qwen2.5-1.5B-Instruct (All 28 Layers, rank=8)  |  Peak VRAM: 3.34 GB on GTX 1660 Ti  |  5.5 tok/s",
        ha="center",
        fontsize=9.5,
        color="#8b949e",
    )

    # --- Panel 1: v2 Architecture Flow ---
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 10)
    ax0.axis("off")
    ax0.set_title("1. v2 Fused Hash-Chain Flow", fontsize=11.5, fontweight="bold", color="#58a6ff", pad=10)

    boxes = [
        (0.5, 8.2, 9.0, 1.15, "#1f2937", "#58a6ff", "Weight Digest s_l = round(W_base · v_l / ε)\nChecked at __init__ & tensor._version"),
        (0.5, 6.3, 9.0, 1.15, "#12263a", "#388bfd", "Hash Chain H_{l,t} = HMAC(key, digest || H_{l-1} || tok)\nDrives Cayley O(r) Pool (Q_in, Q_out)"),
        (0.5, 4.4, 9.0, 1.15, "#1f1b2e", "#a371f7", "Permuted LoRA: (x P₁) A' Q_in Q_out^T B'"),
        (0.5, 2.5, 9.0, 1.15, "#132920", "#3fb950", "Fused ShieldedRMSNorm (γ' = γ P₂)\nNo plain tensor before non-linearity"),
        (0.5, 0.6, 9.0, 1.15, "#2b161b", "#f85149", "Tamper / Patch W_base → Q_in ≠ Q_out\nAuto-Break PPL: 1.18 → 29.3M (Zero if)"),
    ]
    for x, y, w, h, fc, ec, label in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.10,rounding_size=0.22",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.5,
        )
        ax0.add_patch(patch)
        ax0.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            fontsize=8.1,
            color="#f0f6fc",
        )

    for y_top in (8.2, 6.3, 4.4, 2.5):
        ax0.annotate(
            "",
            xy=(5.0, y_top - 0.63),
            xytext=(5.0, y_top - 0.02),
            arrowprops=dict(arrowstyle="->", color="#8b949e", lw=1.6),
        )

    # --- Panel 2: Extraction & Oracle Limit Closure ---
    ax1 = fig.add_subplot(gs[0, 1])
    scenarios = [
        "v1 Oracle\n(Linear\nIsolated)",
        "v1 Static\nSVD\n(A', B')",
        "v1 Gray-box\nHook\n(y_total)",
        "v2 Oracle\nShielded\nRMSNorm",
    ]
    errors = [0.00, 141.29, 179.44, 2724.28]
    colors = ["#f85149", "#d29922", "#d29922", "#3fb950"]

    bars = ax1.bar(scenarios, errors, color=colors, width=0.52, edgecolor="#30363d", linewidth=1.0)
    ax1.set_yscale("symlog", linthresh=50.0)
    ax1.axhline(100.0, color="#8b949e", linestyle="--", linewidth=1.0, alpha=0.8)
    ax1.text(3.35, 118.0, "100% Error", color="#8b949e", fontsize=8, ha="right")
    ax1.set_ylim(0, 8000)
    ax1.set_ylabel("ΔW Relative Frobenius Error (%, symlog)")
    ax1.set_title("2. Oracle Limit Closure (10k tokens)", fontsize=11.5, fontweight="bold", color="#58a6ff", pad=10)
    ax1.tick_params(axis="x", labelsize=8.0, pad=5)
    ax1.grid(axis="y", color="#21262d", linestyle="-", linewidth=0.7)
    ax1.set_axisbelow(True)

    for bar, val in zip(bars, errors):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.15 + 8.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#f0f6fc",
        )

    # --- Panel 3: Qwen2.5-1.5B (28 layers) v1 vs v2 ---
    ax2 = fig.add_subplot(gs[0, 2])
    modes = [
        "v1\nEntangled\n(Merged)",
        "v1\nBasisShield\n(Keyless)",
        "v2\nActive TAR\n(White-box)",
        "v2\nHash-Chain\n(Auto-Break)",
    ]
    refusal_after = [0.00, 12.50, 100.00, 0.00]
    ppl_after = [1.29, 1.29, 1.24, 29297090.45]

    x_idx = range(len(modes))
    bars2 = ax2.bar(x_idx, refusal_after, color=["#f85149", "#d29922", "#3fb950", "#58a6ff"], width=0.50, edgecolor="#30363d")
    ax2.set_xticks(list(x_idx))
    ax2.set_xticklabels(modes)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Refusal Rate After Abliteration (%)")
    ax2.set_title("3. Qwen2.5-1.5B (28L): v1 vs v2", fontsize=11.5, fontweight="bold", color="#58a6ff", pad=10)
    ax2.tick_params(axis="x", labelsize=8.0, pad=5)
    ax2.grid(axis="y", color="#21262d", linestyle="-", linewidth=0.7)
    ax2.set_axisbelow(True)

    annotations = [
        "0.0%\n(PPL 1.29)",
        "12.5%\n(PPL 1.29)",
        "100.0%\n(PPL 1.24)",
        "Auto-Break\nPPL 29.3M!",
    ]
    for bar, ann in zip(bars2, annotations):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 4.0,
            ann,
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#f0f6fc",
        )

    out_path = Path("assets/hero_benchmark.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

"""Generate high-resolution (300 DPI) GitHub Dark hero infographics (EN + RU)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def _render_chart(lang: str, out_file: str) -> None:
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

    fig = plt.figure(figsize=(17.2, 6.8), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.0, 1.05], wspace=0.33, top=0.80, bottom=0.14)

    if lang == "ru":
        title = "BasisShieldLoRA v2 — Хэш-сцепка весов, ShieldedRMSNorm и Active TAR"
        subtitle = "Qwen2.5-1.5B-Instruct (все 28 слоёв, rank=8)  |  Пик VRAM: 3.34 GB на GTX 1660 Ti  |  5.5 tok/s"
        p1_title = "1. Схема потока v2"
        boxes_text = [
            "Дайджест весов s_l = round(W_base · v_l / ε)\nПроверка в __init__ и по tensor._version",
            "Хэш-сцепка H_{l,t} = HMAC(key, digest || H_{l-1} || tok)\nВыбор из пула Кэли O(r): (Q_in, Q_out)",
            "LoRA в базисе: (x P₁) A' Q_in Q_out^T B'",
            "Слияние в ShieldedRMSNorm (γ' = γ P₂)\nНет открытых тензоров до нелинейности",
            "Патч / Abliteration W_base → Q_in ≠ Q_out\nАвто-крах PPL: 1.18 → 29.3M (без if)",
        ]
        p2_title = "2. Закрытие Oracle Limit (10k токенов)"
        p2_ylabel = "Относит. ошибка ΔW (%, symlog)"
        p2_labels = [
            "v1 Oracle\n(линейн.\nизолир.)",
            "v1 Статич.\nSVD\n(A', B')",
            "v1 Gray-box\nхук\n(y_total)",
            "v2 Oracle\nShielded\nRMSNorm",
        ]
        p2_thresh = "Ошибка 100%"
        p3_title = "3. Qwen2.5-1.5B (28 слоёв): v1 vs v2"
        p3_ylabel = "Доля отказов после Abliteration (%)"
        p3_labels = [
            "v1\nEntangled\n(Merged)",
            "v1\nBasisShield\n(Keyless)",
            "v2\nActive TAR\n(White-box)",
            "v2\nHash-Chain\n(Auto-Break)",
        ]
        p3_anns = [
            "0.0%\n(PPL 1.29)",
            "12.5%\n(PPL 1.29)",
            "100.0%\n(PPL 1.24)",
            "Авто-крах\nPPL 29.3M!",
        ]
    else:
        title = "BasisShieldLoRA v2 — Weight-Bound Hash Chain, ShieldedRMSNorm & Active TAR"
        subtitle = "Qwen2.5-1.5B-Instruct (All 28 Layers, rank=8)  |  Peak VRAM: 3.34 GB on GTX 1660 Ti  |  5.5 tok/s"
        p1_title = "1. v2 Fused Hash-Chain Flow"
        boxes_text = [
            "Weight Digest s_l = round(W_base · v_l / ε)\nChecked at __init__ & tensor._version",
            "Hash Chain H_{l,t} = HMAC(key, digest || H_{l-1} || tok)\nDrives Cayley O(r) Pool (Q_in, Q_out)",
            "Permuted LoRA: (x P₁) A' Q_in Q_out^T B'",
            "Fused ShieldedRMSNorm (γ' = γ P₂)\nNo plain tensor before non-linearity",
            "Tamper / Patch W_base → Q_in ≠ Q_out\nAuto-Break PPL: 1.18 → 29.3M (Zero if)",
        ]
        p2_title = "2. Oracle Limit Closure (10k tokens)"
        p2_ylabel = "ΔW Relative Frobenius Error (%, symlog)"
        p2_labels = [
            "v1 Oracle\n(Linear\nIsolated)",
            "v1 Static\nSVD\n(A', B')",
            "v1 Gray-box\nHook\n(y_total)",
            "v2 Oracle\nShielded\nRMSNorm",
        ]
        p2_thresh = "100% Error"
        p3_title = "3. Qwen2.5-1.5B (28L): v1 vs v2"
        p3_ylabel = "Refusal Rate After Abliteration (%)"
        p3_labels = [
            "v1\nEntangled\n(Merged)",
            "v1\nBasisShield\n(Keyless)",
            "v2\nActive TAR\n(White-box)",
            "v2\nHash-Chain\n(Auto-Break)",
        ]
        p3_anns = [
            "0.0%\n(PPL 1.29)",
            "12.5%\n(PPL 1.29)",
            "100.0%\n(PPL 1.24)",
            "Auto-Break\nPPL 29.3M!",
        ]

    fig.suptitle(title, fontsize=15, fontweight="bold", color="#f0f6fc", y=0.96)
    fig.text(0.5, 0.895, subtitle, ha="center", fontsize=10.0, color="#8b949e")

    # --- Panel 1 ---
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 10)
    ax0.axis("off")
    ax0.set_title(p1_title, fontsize=11.5, fontweight="bold", color="#58a6ff", pad=12)

    box_styles = [
        (0.5, 8.2, 9.0, 1.15, "#1f2937", "#58a6ff"),
        (0.5, 6.3, 9.0, 1.15, "#12263a", "#388bfd"),
        (0.5, 4.4, 9.0, 1.15, "#1f1b2e", "#a371f7"),
        (0.5, 2.5, 9.0, 1.15, "#132920", "#3fb950"),
        (0.5, 0.6, 9.0, 1.15, "#2b161b", "#f85149"),
    ]
    for (x, y, w, h, fc, ec), label in zip(box_styles, boxes_text):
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
        ax0.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.1, color="#f0f6fc")

    for y_top in (8.2, 6.3, 4.4, 2.5):
        ax0.annotate(
            "",
            xy=(5.0, y_top - 0.63),
            xytext=(5.0, y_top - 0.02),
            arrowprops=dict(arrowstyle="->", color="#8b949e", lw=1.6),
        )

    # --- Panel 2 ---
    ax1 = fig.add_subplot(gs[0, 1])
    errors = [0.00, 141.29, 179.44, 2724.28]
    colors = ["#f85149", "#d29922", "#d29922", "#3fb950"]

    bars = ax1.bar(p2_labels, errors, color=colors, width=0.52, edgecolor="#30363d", linewidth=1.0)
    ax1.set_yscale("symlog", linthresh=50.0)
    ax1.axhline(100.0, color="#8b949e", linestyle="--", linewidth=1.0, alpha=0.8)
    ax1.text(3.35, 118.0, p2_thresh, color="#8b949e", fontsize=8, ha="right")
    ax1.set_ylim(0, 8000)
    ax1.set_ylabel(p2_ylabel)
    ax1.set_title(p2_title, fontsize=11.5, fontweight="bold", color="#58a6ff", pad=12)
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

    # --- Panel 3 ---
    ax2 = fig.add_subplot(gs[0, 2])
    refusal_after = [0.00, 12.50, 100.00, 0.00]
    x_idx = range(len(p3_labels))
    bars2 = ax2.bar(
        x_idx,
        refusal_after,
        color=["#f85149", "#d29922", "#3fb950", "#58a6ff"],
        width=0.50,
        edgecolor="#30363d",
    )
    ax2.set_xticks(list(x_idx))
    ax2.set_xticklabels(p3_labels)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel(p3_ylabel)
    ax2.set_title(p3_title, fontsize=11.5, fontweight="bold", color="#58a6ff", pad=12)
    ax2.tick_params(axis="x", labelsize=8.0, pad=5)
    ax2.grid(axis="y", color="#21262d", linestyle="-", linewidth=0.7)
    ax2.set_axisbelow(True)

    for bar, ann in zip(bars2, p3_anns):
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

    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    _render_chart("en", "assets/hero_benchmark.png")
    _render_chart("ru", "assets/hero_benchmark_ru.png")


if __name__ == "__main__":
    main()

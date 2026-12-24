import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(exist_ok=True)

# IEEE akademik stil ayarları
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def load_results():
    det = json.loads((RESULTS_DIR / "detection_benchmark.json").read_text(encoding="utf-8"))
    anon = json.loads((RESULTS_DIR / "anonymization_benchmark.json").read_text(encoding="utf-8"))
    return det, anon


def plot_fig1_detection_f1(det: dict) -> None:
    methods = list(det.keys())
    short_labels = ["Pure\nRegex", "spaCy\nNER", "Presidio\n(Default)", "Presidio +\nCustom AZ"]
    f1_overall = [det[m]["overall"]["f1"] for m in methods]
    f1_clean = [det[m]["by_split"]["clean"]["f1"] for m in methods]
    f1_noisy = [det[m]["by_split"]["noisy"]["f1"] for m in methods]

    x = np.arange(len(methods))
    w = 0.25

    fig, ax = plt.subplots(figsize=(6.4, 3.3), dpi=300)
    b1 = ax.bar(x - w, f1_overall, width=w, label="Ümumi F1", color="#1f4e79")
    b2 = ax.bar(x, f1_clean, width=w, label="Təmiz (Clean) F1", color="#4f81bd")
    b3 = ax.bar(x + w, f1_noisy, width=w, label="Çirkli / AZ (Noisy) F1", color="#c0504d")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=7,
            )

    ax.set_ylabel("F1-Score")
    ax.set_title("PII Aşkarlama Metodlarının F1-Score Müqayisəsi (4,000 mətn)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=True, loc="upper left", ncol=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out = FIGURES_DIR / "fig1_detection_f1.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out}")


def plot_fig2_tradeoff(det: dict) -> None:
    methods = list(det.keys())
    colors = ["#2e7d32", "#f57c00", "#1565c0", "#b71c1c"]
    offsets = [(-58, -14), (8, 4), (8, -14), (8, 4)]

    fig, ax = plt.subplots(figsize=(5.8, 3.3), dpi=300)
    for m, col, (dx, dy) in zip(methods, colors, offsets):
        thr = det[m]["throughput_rec_per_sec"]
        rec = det[m]["overall"]["recall"]
        ram = det[m]["peak_ram_mb"]
        ax.scatter(thr, rec, s=max(70, ram / 4.5), color=col, alpha=0.85, edgecolors="black", linewidth=0.8)
        ax.annotate(
            f"{m}\n(RAM: {ram:.0f} MB)",
            xy=(thr, rec),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold" if "Custom" in m else "normal",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Emal Sürəti — Throughput (mətn/san, loqarifmik şkala)")
    ax.set_ylabel("Recall (Məxfilik Tutma Faizi)")
    ax.set_title("Sürət, Recall və Yaddaş (RAM) Arasındakı Trade-off")
    ax.set_ylim(0.05, 1.08)
    ax.set_xlim(50, 200000)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out = FIGURES_DIR / "fig2_detection_tradeoff.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out}")


def plot_fig3_anonymization(anon: dict) -> None:
    ref_unique = anon["reference"]["unique_customers"]
    methods = list(anon["methods"].keys())
    short_labels = ["Redaction /\nMasking", "HMAC-SHA256\nPseudonym.", "Synthetic\n(Faker)"]
    times = [anon["methods"][m]["elapsed_sec"] for m in methods]
    uniques = [anon["methods"][m]["unique_customers_after"] for m in methods]
    colors = ["#4f81bd", "#2e7d32", "#c0504d"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 3.1), dpi=300)

    # Panel A: İcra müddəti
    b1 = ax1.bar(short_labels, times, color=colors, width=0.52)
    for bar in b1:
        h = bar.get_height()
        ax1.annotate(f"{h:.2f}s", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax1.set_ylabel("İcra Müddəti (saniyə)")
    ax1.set_title("(a) 500,000 sətir üzrə icra vaxtı")
    ax1.set_ylim(0, max(times) * 1.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Analitik yararlılıq (Unikal müştəri sayı, log şkala)
    b2 = ax2.bar(short_labels, uniques, color=colors, width=0.52)
    ax2.axhline(ref_unique, color="black", linestyle="--", linewidth=1.0, label=f"Orijinal ({ref_unique:,})")
    for bar, val in zip(b2, uniques):
        ax2.annotate(f"{val:,}", xy=(bar.get_x() + bar.get_width() / 2, val),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    ax2.set_yscale("log")
    ax2.set_ylabel("Unikal Müştəri Sayı (log şkala)")
    ax2.set_title("(b) Analitik yararlılıq (Cardinality)")
    ax2.set_ylim(0.5, 2_000_000)
    ax2.legend(loc="upper left", fontsize=7.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out = FIGURES_DIR / "fig3_anonymization.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out}")


def print_per_entity_table(det: dict) -> None:
    entities = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "AZ_FIN", "CREDIT_CARD"]
    rows = []
    for m, vals in det.items():
        row = {"Method": m}
        for e in entities:
            row[e] = vals["by_entity"][e]["f1"]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "detection_per_entity_f1.csv", index=False)
    print("\n=== ENTITY NÖVLƏRİ ÜZRƏ F1-SCORE CƏDVƏLİ ===")
    print(df.to_string(index=False))


def main() -> None:
    det, anon = load_results()
    plot_fig1_detection_f1(det)
    plot_fig2_tradeoff(det)
    plot_fig3_anonymization(anon)
    print_per_entity_table(det)


if __name__ == "__main__":
    main()
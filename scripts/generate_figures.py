import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(exist_ok=True)

# IEEE akademik stil ayarları (böyüdülmüş ox/legend şriftləri + boz-ton uyğunluğu)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.32,
    "grid.linestyle": "--",
})


def load_results():
    det_raw = json.loads((RESULTS_DIR / "detection_benchmark.json").read_text(encoding="utf-8"))
    anon_raw = json.loads((RESULTS_DIR / "anonymization_benchmark.json").read_text(encoding="utf-8"))
    det = det_raw["methods"] if "methods" in det_raw else det_raw
    return det, anon_raw


def plot_fig1_detection_f1(det: dict) -> None:
    methods = list(det.keys())
    short_labels = ["Pure\nRegex", "spaCy\nNER", "Presidio\n(Default)", "Presidio +\nCustom AZ"]
    f1_overall = [det[m]["overall"]["f1"] for m in methods]
    f1_clean = [det[m]["by_split"]["clean"]["f1"] for m in methods]
    f1_noisy = [det[m]["by_split"]["noisy"]["f1"] for m in methods]

    x = np.arange(len(methods))
    w = 0.26

    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=300)
    b1 = ax.bar(x - w, f1_overall, width=w, label="Ümumi F1", color="#1f4e79", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x, f1_clean, width=w, label="Təmiz (Clean) F1", color="#6baed6", edgecolor="black", linewidth=0.6, hatch="//")
    b3 = ax.bar(x + w, f1_noisy, width=w, label="Çirkli / AZ (Noisy) F1", color="#c0504d", edgecolor="black", linewidth=0.6, hatch="xx")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            )

    ax.set_ylabel("F1-Score")
    ax.set_title("PII Aşkarlama Metodlarının F1-Score Müqayisəsi (10,000 mətn)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(0, 1.16)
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
    markers = ["o", "s", "^", "D"]
    offsets = [(-12, -26), (10, 4), (10, -14), (10, 2)]
    aligns = ["right", "left", "left", "left"]

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=300)
    for m, col, mk, (dx, dy), ha in zip(methods, colors, markers, offsets, aligns):
        thr = det[m]["throughput_rec_per_sec"]
        rec = det[m]["overall"]["recall"]
        ram = det[m]["peak_ram_mb"]
        ax.scatter(thr, rec, s=max(90, ram / 3.2), color=col, marker=mk, alpha=0.9, edgecolors="black", linewidth=0.9, zorder=3)
        ax.annotate(
            f"{m}\n(Pik RAM: {ram:.1f} MB)",
            xy=(thr, rec),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.8,
            ha=ha,
            fontweight="bold" if "Custom" in m else "normal",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Orta Emal Sürəti — Throughput (mətn/san, loq. şkala)")
    ax.set_ylabel("Recall (Aşkarlama Tamlığı)")
    ax.set_title("Sürət, Recall və Pik Yaddaş (RAM) Kompromisi (N=5)")
    ax.set_ylim(0.05, 1.08)
    ax.set_xlim(50, 220000)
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
    short_labels = ["Redaction /\nMasking", "HMAC-SHA256\nPsevdonim.", "Synthetic\n(Faker)"]
    times = [anon["methods"][m]["elapsed_sec"] for m in methods]
    stds = [anon["methods"][m].get("elapsed_sec_stats", {}).get("std", 0.0) for m in methods]
    uniques = [anon["methods"][m]["unique_customers_after"] for m in methods]
    colors = ["#4f81bd", "#2e7d32", "#c0504d"]
    hatches = ["", "//", "xx"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.5), dpi=300)

    # Panel A: Orta icra müddəti ± SD
    b1 = ax1.bar(short_labels, times, yerr=stds, capsize=4, color=colors, width=0.52, edgecolor="black", linewidth=0.7)
    for bar, ht in zip(b1, hatches):
        bar.set_hatch(ht)
    for bar, t, sd in zip(b1, times, stds):
        lbl = f"{t:.3f}±{sd:.2f}s" if sd >= 0.01 else f"{t:.3f}s"
        ax1.annotate(lbl, xy=(bar.get_x() + bar.get_width() / 2, t + sd),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_ylabel("Orta İcra Müddəti ± SD (saniyə)")
    rows_cnt = anon["reference"].get("rows", 2_000_000)
    ax1.set_title(f"(a) {rows_cnt:,} sətir üzrə icra vaxtı (N=5)")
    ax1.set_ylim(0, max(t + s for t, s in zip(times, stds)) * 1.22)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Analitik yararlılıq (Unikal müştəri sayı, log şkala)
    b2 = ax2.bar(short_labels, uniques, color=colors, width=0.52, edgecolor="black", linewidth=0.7)
    for bar, ht in zip(b2, hatches):
        bar.set_hatch(ht)
    ax2.axhline(ref_unique, color="black", linestyle="--", linewidth=1.2, label=f"Orijinal ({ref_unique:,})")
    for bar, val in zip(b2, uniques):
        ax2.annotate(f"{val:,}", xy=(bar.get_x() + bar.get_width() / 2, val),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_yscale("log")
    ax2.set_ylabel("Unikal Müştəri Sayı (loq. şkala)")
    ax2.set_title("(b) Analitik yararlılıq (GROUP BY)")
    ax2.set_ylim(0.5, max(uniques) * 8)
    ax2.legend(loc="upper left", frameon=True)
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

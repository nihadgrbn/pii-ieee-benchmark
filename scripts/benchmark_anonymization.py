import gc
import hashlib
import hmac
import json
import math
import statistics
import time
from pathlib import Path

import pandas as pd
import psutil
from faker import Faker

DATA_PATH = Path("data/structured_records.csv")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

N_RUNS = 5
T_CRIT_95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 10: 2.262}
SECRET_KEY = b"aztu-ieee-pii-benchmark-secret-key-2026"
PII_COLS = ["full_name", "email", "phone_az", "fin_code", "card_number"]


def summarize_runs(values: list[float], digits: int = 3) -> dict:
    n = len(values)
    mean_v = statistics.mean(values)
    std_v = statistics.stdev(values) if n > 1 else 0.0
    t_crit = T_CRIT_95.get(n, 1.96)
    ci95 = t_crit * (std_v / math.sqrt(n)) if n > 1 else 0.0
    return {
        "mean": round(mean_v, digits),
        "std": round(std_v, digits),
        "ci95": round(ci95, digits),
        "runs": [round(v, digits) for v in values],
    }


def hmac_token(val: str) -> str:
    return hmac.new(SECRET_KEY, val.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def compute_utility(df: pd.DataFrame, ref_nunique: int, ref_top5: list[float]) -> dict:
    """GROUP BY email üzrə unikal müştəri sayı və Top-5 xərcləmə uyğunluğunu yoxlayır."""
    cur_nunique = int(df["email"].nunique())
    cur_top5 = [round(v, 2) for v in df.groupby("email")["amount_azn"].sum().nlargest(5).tolist()]
    cardinality_ratio = round(cur_nunique / ref_nunique, 4) if ref_nunique else 0.0
    top5_exact_match = (cur_top5 == ref_top5)
    return {
        "unique_customers_after": cur_nunique,
        "cardinality_preservation": cardinality_ratio,
        "top5_revenue_exact_match": top5_exact_match,
    }


def run_masking(df_orig: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    df = df_orig.copy()
    proc = psutil.Process()
    t0 = time.perf_counter()

    df["full_name"] = "<PERSON>"
    df["email"] = "<EMAIL>"
    df["phone_az"] = "****-**-**"
    df["fin_code"] = "<FIN>"
    df["card_number"] = "****-****-****-" + df["card_number"].str[-4:]

    elapsed = time.perf_counter() - t0
    peak_ram = proc.memory_info().rss / (1024 * 1024)
    return df, elapsed, peak_ram


def run_hmac(df_orig: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    df = df_orig.copy()
    proc = psutil.Process()
    t0 = time.perf_counter()

    for col in PII_COLS:
        df[col] = df[col].map(hmac_token)

    elapsed = time.perf_counter() - t0
    peak_ram = proc.memory_info().rss / (1024 * 1024)
    return df, elapsed, peak_ram


def run_faker_surrogate(df_orig: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    df = df_orig.copy()
    fake = Faker("en_US")
    Faker.seed(123)
    proc = psutil.Process()
    n = len(df)
    t0 = time.perf_counter()

    df["full_name"] = [f"{fake.first_name()} {fake.last_name()}" for _ in range(n)]
    df["email"] = [f"anon_{i}@example.org" for i in range(n)]
    df["phone_az"] = [f"+994 50 {100 + (i % 900)} {10 + (i % 90)} {10 + ((i * 7) % 90)}" for i in range(n)]
    df["fin_code"] = [f"SYN{i:04d}"[-7:] for i in range(n)]
    df["card_number"] = [f"40000000{i:08d}"[-16:] for i in range(n)]

    elapsed = time.perf_counter() - t0
    peak_ram = proc.memory_info().rss / (1024 * 1024)
    return df, elapsed, peak_ram


def main() -> None:
    print(f"500,000 sətirlik structured_records.csv yüklənir (N_RUNS={N_RUNS})...")
    df_orig = pd.read_csv(DATA_PATH, dtype={"card_number": str, "phone_az": str, "fin_code": str})
    n_rows = len(df_orig)

    ref_nunique = int(df_orig["email"].nunique())
    ref_top5 = [round(v, 2) for v in df_orig.groupby("email")["amount_azn"].sum().nlargest(5).tolist()]
    print(f"Orijinal baza: {n_rows:,} sətir | Unikal müştəri: {ref_nunique:,}\n")

    methods = [
        ("Redaction / Masking", run_masking),
        ("HMAC-SHA256 Pseudonymization", run_hmac),
        ("Synthetic Surrogate (Faker)", run_faker_surrogate),
    ]

    full_results = {
        "n_runs": N_RUNS,
        "reference": {"rows": n_rows, "unique_customers": ref_nunique, "top5_revenue": ref_top5},
        "methods": {},
    }
    summary_rows = []

    for name, fn in methods:
        print(f"İşlədilir ({N_RUNS} təkrar): {name}...")
        times, throughputs, rams = [], [], []
        utility = None

        for run_idx in range(1, N_RUNS + 1):
            gc.collect()
            df_out, elapsed, peak_ram = fn(df_orig)
            tp = n_rows / elapsed
            times.append(elapsed)
            throughputs.append(tp)
            rams.append(peak_ram)
            print(f"  Təkrar {run_idx}/{N_RUNS}: {elapsed:.3f} s | {tp:,.1f} sətir/s | RAM: {peak_ram:.1f} MB")
            if run_idx == 1:
                utility = compute_utility(df_out, ref_nunique, ref_top5)
            del df_out
            gc.collect()

        t_stat = summarize_runs(times, digits=3)
        tp_stat = summarize_runs(throughputs, digits=1)
        ram_stat = summarize_runs(rams, digits=1)

        full_results["methods"][name] = {
            "elapsed_sec": t_stat["mean"],
            "elapsed_sec_stats": t_stat,
            "throughput_rows_per_sec": tp_stat["mean"],
            "throughput_stats": tp_stat,
            "peak_ram_mb": ram_stat["mean"],
            "peak_ram_stats": ram_stat,
            **utility,
        }
        summary_rows.append({
            "Method": name,
            "Time_Mean_s": t_stat["mean"],
            "Time_SD_s": t_stat["std"],
            "Time_CI95_s": t_stat["ci95"],
            "Throughput_Mean_rows_s": tp_stat["mean"],
            "Peak_RAM_Mean_MB": ram_stat["mean"],
            "Unique_After": utility["unique_customers_after"],
            "Top5_Match": utility["top5_revenue_exact_match"],
        })

    (RESULTS_DIR / "anonymization_benchmark.json").write_text(
        json.dumps(full_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(RESULTS_DIR / "anonymization_summary.csv", index=False)

    print(f"\n=== ANONYMIZATION BENCHMARK YEKUNU (500,000 sətir, {N_RUNS} təkrar) ===")
    print(df_sum.to_string(index=False))
    print("\n[OK] Nəticələr results/anonymization_benchmark.json və results/anonymization_summary.csv fayllarına yazıldı.")


if __name__ == "__main__":
    main()

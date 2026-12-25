import gc
import json
import math
import re
import statistics
import time
from pathlib import Path

import pandas as pd
import psutil
import spacy
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer

DATA_PATH = Path("data/unstructured_eval.jsonl")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

N_RUNS = 5
T_CRIT_95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 10: 2.262}
TARGET_ENTITIES = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "AZ_FIN", "CREDIT_CARD"]

REGEX_PATTERNS = {
    "EMAIL_ADDRESS": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "PHONE_NUMBER": re.compile(
        r"(?:\+994[\s-]?(?:50|51|55|70|77|99)[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}|\b0(?:50|51|55|70|77|99)-\d{3}-\d{2}-\d{2}\b)"
    ),
    "CREDIT_CARD": re.compile(r"\b4\d{15}\b"),
    "AZ_FIN": re.compile(r"\b(?=[A-HJ-NP-Z0-9]{7}\b)(?=.*[A-HJ-NP-Z])(?=.*\d)[A-HJ-NP-Z0-9]{7}\b"),
}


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


def load_dataset(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def dedupe_spans(spans: list[tuple[int, int, str, float]]) -> list[tuple[int, int, str]]:
    spans_sorted = sorted(spans, key=lambda x: (-x[3], x[0], -(x[1] - x[0])))
    kept = []
    for s, e, t, score in spans_sorted:
        overlap = any(t == kt and max(s, ks) < min(e, ke) for ks, ke, kt in kept)
        if not overlap:
            kept.append((s, e, t))
    return kept


def spans_match(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    if inter == 0:
        return False
    union = max(a_end, b_end) - min(a_start, b_start)
    return (inter / union) >= 0.5


def evaluate_predictions(records: list[dict], preds_per_rec: list[list[tuple[int, int, str]]]) -> dict:
    overall = {"tp": 0, "fp": 0, "fn": 0}
    by_split = {"clean": {"tp": 0, "fp": 0, "fn": 0}, "noisy": {"tp": 0, "fp": 0, "fn": 0}}
    by_entity = {e: {"tp": 0, "fp": 0, "fn": 0} for e in TARGET_ENTITIES}

    for rec, preds in zip(records, preds_per_rec):
        split = rec["split"]
        golds = [(e["start"], e["end"], e["type"]) for e in rec["entities"]]
        matched_gold = set()

        for ps, pe, pt in preds:
            if pt not in by_entity:
                continue
            found_idx = None
            for idx, (gs, ge, gt) in enumerate(golds):
                if idx not in matched_gold and pt == gt and spans_match(ps, pe, gs, ge):
                    found_idx = idx
                    break
            if found_idx is not None:
                matched_gold.add(found_idx)
                overall["tp"] += 1
                by_split[split]["tp"] += 1
                by_entity[pt]["tp"] += 1
            else:
                overall["fp"] += 1
                by_split[split]["fp"] += 1
                by_entity[pt]["fp"] += 1

        for idx, (_, _, gt) in enumerate(golds):
            if idx not in matched_gold:
                overall["fn"] += 1
                by_split[split]["fn"] += 1
                by_entity[gt]["fn"] += 1

    def calc_prf(d: dict) -> dict:
        tp, fp, fn = d["tp"], d["fp"], d["fn"]
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        return {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
        }

    return {
        "overall": calc_prf(overall),
        "by_split": {k: calc_prf(v) for k, v in by_split.items()},
        "by_entity": {k: calc_prf(v) for k, v in by_entity.items()},
    }


def bench_regex(records: list[dict], n_runs: int) -> tuple[list, list[float], list[float]]:
    proc = psutil.Process()
    times, rams = [], []
    last_preds = []
    for run_idx in range(1, n_runs + 1):
        gc.collect()
        peak_ram = proc.memory_info().rss / (1024 * 1024)
        t0 = time.perf_counter()
        all_preds = []
        for rec in records:
            text = rec["text"]
            spans = []
            for etype, pat in REGEX_PATTERNS.items():
                for m in pat.finditer(text):
                    spans.append((m.start(), m.end(), etype, 1.0))
            all_preds.append(dedupe_spans(spans))
        elapsed = time.perf_counter() - t0
        peak_ram = max(peak_ram, proc.memory_info().rss / (1024 * 1024))
        times.append(elapsed)
        rams.append(peak_ram)
        last_preds = all_preds
        print(f"  [Pure Regex] Təkrar {run_idx}/{n_runs}: {elapsed:.4f} s | {len(records)/elapsed:,.1f} mətn/s | RAM: {peak_ram:.1f} MB")
    return last_preds, times, rams


def bench_spacy(records: list[dict], n_runs: int) -> tuple[list, list[float], list[float]]:
    nlp = spacy.load("en_core_web_lg")
    proc = psutil.Process()
    texts = [r["text"] for r in records]
    # Kiçik warm-up
    _ = list(nlp.pipe(texts[:16], batch_size=16))
    times, rams = [], []
    last_preds = []
    for run_idx in range(1, n_runs + 1):
        gc.collect()
        peak_ram = proc.memory_info().rss / (1024 * 1024)
        t0 = time.perf_counter()
        all_preds = []
        for doc in nlp.pipe(texts, batch_size=64):
            spans = [(ent.start_char, ent.end_char, "PERSON", 0.85) for ent in doc.ents if ent.label_ == "PERSON"]
            all_preds.append(dedupe_spans(spans))
        elapsed = time.perf_counter() - t0
        peak_ram = max(peak_ram, proc.memory_info().rss / (1024 * 1024))
        times.append(elapsed)
        rams.append(peak_ram)
        last_preds = all_preds
        print(f"  [spaCy NER] Təkrar {run_idx}/{n_runs}: {elapsed:.3f} s | {len(records)/elapsed:,.1f} mətn/s | RAM: {peak_ram:.1f} MB")
    return last_preds, times, rams


def build_presidio_az() -> AnalyzerEngine:
    analyzer = AnalyzerEngine()
    az_phone = PatternRecognizer(
        supported_entity="PHONE_NUMBER",
        name="AzPhoneRecognizer",
        patterns=[
            Pattern(
                name="az_intl_phone",
                regex=r"\+994[\s-]?(?:50|51|55|70|77|99)[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}",
                score=0.90,
            ),
            Pattern(
                name="az_local_phone",
                regex=r"\b0(?:50|51|55|70|77|99)-\d{3}-\d{2}-\d{2}\b",
                score=0.85,
            ),
        ],
        context=["tel", "nomre", "phone", "call", "mobile"],
    )
    az_fin = PatternRecognizer(
        supported_entity="AZ_FIN",
        name="AzFinRecognizer",
        patterns=[
            Pattern(
                name="az_fin_code",
                regex=r"\b(?=[A-HJ-NP-Z0-9]{7}\b)(?=.*[A-HJ-NP-Z])(?=.*\d)[A-HJ-NP-Z0-9]{7}\b",
                score=0.85,
            )
        ],
        context=["fin", "kodu", "identity", "vesiqe"],
    )
    analyzer.registry.add_recognizer(az_phone)
    analyzer.registry.add_recognizer(az_fin)
    return analyzer


def bench_presidio(records: list[dict], custom_az: bool, n_runs: int) -> tuple[list, list[float], list[float]]:
    analyzer = build_presidio_az() if custom_az else AnalyzerEngine()
    entities = TARGET_ENTITIES if custom_az else ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD"]
    label = "Presidio + Custom AZ" if custom_az else "Presidio (Default)"
    proc = psutil.Process()
    # Kiçik warm-up
    for rec in records[:10]:
        analyzer.analyze(text=rec["text"], entities=entities, language="en")

    times, rams = [], []
    last_preds = []
    for run_idx in range(1, n_runs + 1):
        gc.collect()
        peak_ram = proc.memory_info().rss / (1024 * 1024)
        t0 = time.perf_counter()
        all_preds = []
        for i, rec in enumerate(records, 1):
            res = analyzer.analyze(text=rec["text"], entities=entities, language="en")
            spans = [(r.start, r.end, r.entity_type, r.score) for r in res]
            all_preds.append(dedupe_spans(spans))
            if i % 2000 == 0:
                peak_ram = max(peak_ram, proc.memory_info().rss / (1024 * 1024))
        elapsed = time.perf_counter() - t0
        peak_ram = max(peak_ram, proc.memory_info().rss / (1024 * 1024))
        times.append(elapsed)
        rams.append(peak_ram)
        last_preds = all_preds
        print(f"  [{label}] Təkrar {run_idx}/{n_runs}: {elapsed:.3f} s | {len(records)/elapsed:,.1f} mətn/s | RAM: {peak_ram:.1f} MB")
    return last_preds, times, rams


def main() -> None:
    records = load_dataset(DATA_PATH)
    print(f"Dataset yükləndi: {len(records):,} mətn (N_RUNS={N_RUNS})\n")

    methods = [
        ("Pure Regex", lambda: bench_regex(records, N_RUNS)),
        ("spaCy NER", lambda: bench_spacy(records, N_RUNS)),
        ("Presidio (Default)", lambda: bench_presidio(records, custom_az=False, n_runs=N_RUNS)),
        ("Presidio + Custom AZ", lambda: bench_presidio(records, custom_az=True, n_runs=N_RUNS)),
    ]

    full_results = {"n_runs": N_RUNS, "methods": {}}
    summary_rows = []

    for name, fn in methods:
        print(f"İşlədilir ({N_RUNS} təkrar): {name}...")
        preds, times, rams = fn()
        metrics = evaluate_predictions(records, preds)
        throughputs = [len(records) / t for t in times]

        t_stat = summarize_runs(times, digits=3)
        tp_stat = summarize_runs(throughputs, digits=1)
        ram_stat = summarize_runs(rams, digits=1)

        full_results["methods"][name] = {
            "elapsed_sec": t_stat["mean"],
            "elapsed_sec_stats": t_stat,
            "throughput_rec_per_sec": tp_stat["mean"],
            "throughput_stats": tp_stat,
            "peak_ram_mb": ram_stat["mean"],
            "peak_ram_stats": ram_stat,
            **metrics,
        }
        summary_rows.append({
            "Method": name,
            "Precision": metrics["overall"]["precision"],
            "Recall": metrics["overall"]["recall"],
            "F1_Overall": metrics["overall"]["f1"],
            "F1_Clean": metrics["by_split"]["clean"]["f1"],
            "F1_Noisy": metrics["by_split"]["noisy"]["f1"],
            "Throughput_Mean_rec_s": tp_stat["mean"],
            "Time_Mean_s": t_stat["mean"],
            "Time_SD_s": t_stat["std"],
            "Time_CI95_s": t_stat["ci95"],
            "Peak_RAM_Mean_MB": ram_stat["mean"],
        })

    (RESULTS_DIR / "detection_benchmark.json").write_text(
        json.dumps(full_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    df = pd.DataFrame(summary_rows)
    df.to_csv(RESULTS_DIR / "detection_summary.csv", index=False)

    print(f"\n=== DETECTION BENCHMARK YEKUNU ({N_RUNS} təkrar) ===")
    print(df.to_string(index=False))
    print("\n[OK] Nəticələr results/detection_benchmark.json və results/detection_summary.csv fayllarına yazıldı.")


if __name__ == "__main__":
    main()

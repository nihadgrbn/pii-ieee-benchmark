import json
import re
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import psutil
import spacy
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer

DATA_PATH = Path("data/unstructured_eval.jsonl")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

TARGET_ENTITIES = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "AZ_FIN", "CREDIT_CARD"]

# 1. Pure Regex pattern-ləri
REGEX_PATTERNS = {
    "EMAIL_ADDRESS": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "PHONE_NUMBER": re.compile(
        r"(?:\+994[\s-]?(?:50|51|55|70|77|99)[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}|\b0(?:50|51|55|70|77|99)-\d{3}-\d{2}-\d{2}\b)"
    ),
    "CREDIT_CARD": re.compile(r"\b4\d{15}\b"),
    "AZ_FIN": re.compile(r"\b(?=[A-HJ-NP-Z0-9]{7}\b)(?=.*[A-HJ-NP-Z])(?=.*\d)[A-HJ-NP-Z0-9]{7}\b"),
}


def load_dataset(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def dedupe_spans(spans: list[tuple[int, int, str, float]]) -> list[tuple[int, int, str]]:
    """Eyni entity növü üzrə üst-üstə düşən nəticələrdən ən yüksək ballısını saxlayır."""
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


def run_regex(records: list[dict]) -> tuple[list, float, float]:
    proc = psutil.Process()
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
    return all_preds, elapsed, peak_ram


def run_spacy(records: list[dict]) -> tuple[list, float, float]:
    nlp = spacy.load("en_core_web_lg")
    proc = psutil.Process()
    peak_ram = proc.memory_info().rss / (1024 * 1024)
    texts = [r["text"] for r in records]
    t0 = time.perf_counter()
    all_preds = []
    for doc in nlp.pipe(texts, batch_size=64):
        spans = [(ent.start_char, ent.end_char, "PERSON", 0.85) for ent in doc.ents if ent.label_ == "PERSON"]
        all_preds.append(dedupe_spans(spans))
    elapsed = time.perf_counter() - t0
    peak_ram = max(peak_ram, proc.memory_info().rss / (1024 * 1024))
    return all_preds, elapsed, peak_ram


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


def run_presidio(records: list[dict], custom_az: bool) -> tuple[list, float, float]:
    analyzer = build_presidio_az() if custom_az else AnalyzerEngine()
    entities = TARGET_ENTITIES if custom_az else ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD"]
    label = "Presidio + Custom AZ" if custom_az else "Presidio (Default)"
    proc = psutil.Process()
    peak_ram = proc.memory_info().rss / (1024 * 1024)

    t0 = time.perf_counter()
    all_preds = []
    for i, rec in enumerate(records, 1):
        res = analyzer.analyze(text=rec["text"], entities=entities, language="en")
        spans = [(r.start, r.end, r.entity_type, r.score) for r in res]
        all_preds.append(dedupe_spans(spans))
        if i % 1000 == 0:
            print(f"  [{label}] {i}/{len(records)} mətn emal olundu...")
            peak_ram = max(peak_ram, proc.memory_info().rss / (1024 * 1024))
    elapsed = time.perf_counter() - t0
    peak_ram = max(peak_ram, proc.memory_info().rss / (1024 * 1024))
    return all_preds, elapsed, peak_ram


def main() -> None:
    records = load_dataset(DATA_PATH)
    print(f"Dataset yükləndi: {len(records):,} mətn\n")

    methods = [
        ("Pure Regex", lambda: run_regex(records)),
        ("spaCy NER", lambda: run_spacy(records)),
        ("Presidio (Default)", lambda: run_presidio(records, custom_az=False)),
        ("Presidio + Custom AZ", lambda: run_presidio(records, custom_az=True)),
    ]

    full_results = {}
    summary_rows = []

    for name, fn in methods:
        print(f"İşlədilir: {name}...")
        preds, elapsed, peak_ram = fn()
        metrics = evaluate_predictions(records, preds)
        throughput = len(records) / elapsed
        latency_ms = (elapsed / len(records)) * 1000

        full_results[name] = {
            "elapsed_sec": round(elapsed, 3),
            "throughput_rec_per_sec": round(throughput, 2),
            "latency_ms_per_rec": round(latency_ms, 3),
            "peak_ram_mb": round(peak_ram, 1),
            **metrics,
        }
        summary_rows.append({
            "Method": name,
            "Precision": metrics["overall"]["precision"],
            "Recall": metrics["overall"]["recall"],
            "F1_Overall": metrics["overall"]["f1"],
            "F1_Clean": metrics["by_split"]["clean"]["f1"],
            "F1_Noisy": metrics["by_split"]["noisy"]["f1"],
            "Throughput_rec_s": round(throughput, 1),
            "Time_s": round(elapsed, 2),
            "Peak_RAM_MB": round(peak_ram, 1),
        })

    (RESULTS_DIR / "detection_benchmark.json").write_text(
        json.dumps(full_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    df = pd.DataFrame(summary_rows)
    df.to_csv(RESULTS_DIR / "detection_summary.csv", index=False)

    print("\n=== DETECTION BENCHMARK YEKUNU ===")
    print(df.to_string(index=False))
    print("\n[OK] Nəticələr results/detection_benchmark.json və results/detection_summary.csv fayllarına yazıldı.")


if __name__ == "__main__":
    main()
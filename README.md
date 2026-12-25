# Automated PII Detection & De-identification Benchmark in Python Data Pipelines

Reproducible empirical benchmark (`N = 5` repeated runs with warm-up, `gc.collect()`, SD, and 95% Student-$t$ CI) accompanying the IEEE-formatted research paper:

- **AZ:** *Python Data Pipeline-larında Şəxsi Məlumatların (PII) Aşkarlanması və De-identifikasiya Üsullarının Performans və Analitik Yararlılıq Müqayisəsi*
- **EN:** *Performance and Analytical Utility Comparison of Automated PII Detection and De-identification Methods in Python Data Pipelines*

**Author:** Nihad Qurbanlı — Higher Education Institute, Azerbaijan Technical University (AzTU), Baku, Azerbaijan

> **Data Ethics:** All records used in these benchmarks are synthetically generated (`SEED = 42`); no real personal data was collected or processed.

## Repository Structure

```text
pii-ieee-benchmark/
├── scripts/
│   ├── generate_data.py            # Seeded (SEED=42) synthetic dataset generator
│   ├── benchmark_detection.py      # 5-run benchmark: Pure Regex, spaCy NER, Presidio, Presidio + Custom AZ
│   ├── benchmark_anonymization.py  # 5-run benchmark: Masking, HMAC-SHA256, Faker + GROUP BY utility test
│   └── generate_figures.py         # 300 DPI grayscale-safe IEEE matplotlib figures with ±SD error bars
├── results/                        # Raw JSON (per-run metrics, SD, 95% CI) and summary CSV outputs
├── figures/                        # Generated 300 DPI figures embedded in the paper
└── .gitignore                      # Excludes .venv/ and raw synthetic data/
```

## Key Benchmark Results (`N = 5` Runs)

### 1. PII Detection (4,000 texts | 17,970 ground-truth PII entities)

| Method | Precision | Recall | F1 (Overall) | F1 (Clean) | F1 (Noisy/AZ) | Mean Time ± SD (s) | 95% CI (s) | Throughput (rec/s) | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure Regex | **1.0000** | 0.7774 | 0.8748 | 0.8746 | 0.8750 | **0.062 ± 0.002** | ±0.003 | **64,299.0** | **133.7** |
| spaCy NER (`en_core_web_lg`)* | 0.7487 | 0.1532 | 0.2544 | 0.3494 | 0.1576 | 7.578 ± 0.308 | ±0.382 | 528.6 | 771.5 |
| Presidio (Default) | 0.9222 | 0.7054 | 0.7993 | 0.8597 | 0.7384 | 32.523 ± 2.851 | ±3.539 | 123.8 | 783.2 |
| **Presidio + Custom AZ** | 0.9228 | **0.9306** | **0.9267** | **0.9771** | **0.8755** | 28.994 ± 3.288 | ±4.082 | 139.2 | 785.5 |

*\*`spaCy NER` targets only the `PERSON` entity class; overall Recall is evaluated across all 5 PII classes (17,970 entities).*

### 2. De-identification & Analytical Utility (500,000 rows | 2.5M field operations)

| Method | Mean Time ± SD (s) | 95% CI (s) | Throughput (rows/s) | Peak RAM (MB) | Unique Customers (Orig: 49,999) | Top-5 `GROUP BY` Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Redaction / Masking | **0.123 ± 0.008** | ±0.010 | **4,084,014** | **264.7** | 1 | No |
| **HMAC-SHA256 Pseudonymization*** | 9.304 ± 1.378 | ±1.711 | 54,866 | 384.2 | **49,999** | **Yes** |
| Synthetic Surrogate (Faker) | 3.349 ± 0.369 | ±0.458 | 150,699 | 380.2 | 500,000 | No |

*\*Uses 64-bit truncated tokens (`[0:16]` hex) for this 500k-row benchmark; 128-bit or full 256-bit HMAC tokens are recommended for larger production datasets.*

## Figures

![PII Detection F1-Score Comparison](figures/fig1_detection_f1.png)

![Speed, Recall, and Peak RAM Trade-off](figures/fig2_detection_tradeoff.png)

![De-identification Runtime and Analytical Utility](figures/fig3_anonymization.png)

## How to Reproduce

Tested on **Windows 11 (64-bit, build 26300), Intel64 (6 phys / 12 log cores), 15.71 GB RAM, Python 3.13.3** with `presidio-analyzer 2.2.366`, `presidio-anonymizer 2.2.366`, `spacy 3.8.21` (`en_core_web_lg 3.8.0`), `faker 40.83.0`, `pandas 3.1.2`, and `psutil 7.2.2`.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install presidio-analyzer presidio-anonymizer spacy faker pandas matplotlib psutil
python -m spacy download en_core_web_lg

python scripts\generate_data.py
python scripts\benchmark_detection.py
python scripts\benchmark_anonymization.py
python scripts\generate_figures.py
```

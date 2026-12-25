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
│   ├── generate_data.py            # Seeded (SEED=42) synthetic dataset generator (10K texts, 2M rows)
│   ├── benchmark_detection.py      # 5-run benchmark: Pure Regex, spaCy NER, Presidio, Presidio + Custom AZ
│   ├── benchmark_anonymization.py  # 5-run benchmark: Masking, HMAC-SHA256, Faker + GROUP BY utility test
│   └── generate_figures.py         # 300 DPI grayscale-safe IEEE matplotlib figures with ±SD error bars
├── results/                        # Raw JSON (per-run metrics, SD, 95% CI) and summary CSV outputs
├── figures/                        # Generated 300 DPI figures embedded in the paper
└── .gitignore                      # Excludes .venv/ and raw synthetic data/
```

## Key Benchmark Results (`N = 5` Runs)

### 1. PII Detection (10,000 texts | 45,007 ground-truth PII entities)

| Method | Precision | Recall | F1 (Overall) | F1 (Clean) | F1 (Noisy/AZ) | Mean Time ± SD (s) | 95% CI Half-Width (s) | Throughput (rec/s) | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure Regex | **1.0000** | 0.7778 | 0.8750 | 0.8748 | 0.8752 | **0.145 ± 0.009** | ±0.011 | **69,291.6** | **151.5** |
| spaCy NER (`en_core_web_lg`)* | 0.7360 | 0.1523 | 0.2524 | 0.3477 | 0.1560 | 20.335 ± 2.288 | ±2.840 | 497.0 | 792.5 |
| Presidio (Default) | 0.9187 | 0.7058 | 0.7983 | 0.8600 | 0.7362 | 72.577 ± 3.613 | ±4.485 | 138.1 | 683.9 |
| **Presidio + Custom AZ** | 0.9200 | **0.9301** | **0.9250** | **0.9764** | **0.8731** | 66.133 ± 5.700 | ±7.076 | 152.1 | 797.1 |

*\*`spaCy NER` targets only the `PERSON` entity class; overall Recall is evaluated across all 5 PII classes (45,007 entities).*

### 2. De-identification & Analytical Utility (2,000,000 rows | 10M field operations)

| Method | Mean Time ± SD (s) | 95% CI Half-Width (s) | Throughput (rows/s) | Peak RAM (MB) | Unique Customers (Orig: 199,991) | Top-5 `GROUP BY` Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Redaction / Masking | **0.491 ± 0.047** | ±0.059 | **4,104,634** | **897.3** | 1 | No |
| **HMAC-SHA256 Pseudonymization*** | 27.108 ± 1.654 | ±2.053 | 73,982 | 1,385.0 | **199,991** | **Yes** |
| Synthetic Surrogate (Faker) | 11.610 ± 0.088 | ±0.110 | 172,278 | 1,374.3 | 2,000,000 | No |

*\*Uses 64-bit truncated tokens (`[0:16]` hex) for this benchmark; 128-bit or full 256-bit HMAC tokens are recommended for larger production datasets.*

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

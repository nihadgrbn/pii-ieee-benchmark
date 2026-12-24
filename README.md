# Automated PII Detection & Anonymization Benchmark in Python Data Pipelines

Reproducible empirical benchmark accompanying the IEEE-formatted research paper:

- **AZ:** *Python Data Pipeline-larında Şəxsi Məlumatların (PII) Avtomatik Aşkarlanması və Anonimləşdirmə Üsullarının Performans və Dəqiqlik Müqayisəsi*
- **EN:** *Performance and Accuracy Comparison of Automated PII Detection and Anonymization Methods in Python Data Pipelines*

**Author:** Nihad Qurbanlı — Azerbaijan Technical University (AzTU), Higher Education Institute (Group M656a5)

## Repository Structure

```text
pii-ieee-benchmark/
├── scripts/
│   ├── generate_data.py            # Seeded (SEED=42) synthetic dataset generator
│   ├── benchmark_detection.py      # Pure Regex, spaCy NER, Presidio, Presidio + Custom AZ
│   ├── benchmark_anonymization.py  # Masking, HMAC-SHA256, Faker + GROUP BY utility test
│   └── generate_figures.py         # 300 DPI IEEE-style matplotlib figures
├── results/                        # Raw JSON and summary CSV benchmark outputs
├── figures/                        # Generated 300 DPI figures embedded in the paper
└── .gitignore                      # Excludes .venv/ and raw synthetic data/
```

## Key Benchmark Results

### 1. PII Detection (4,000 texts | 17,970 ground-truth PII entities)

| Method | Precision | Recall | F1 (Overall) | F1 (Clean) | F1 (Noisy/AZ) | Throughput (rec/s) | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure Regex | **1.0000** | 0.7774 | 0.8748 | 0.8746 | 0.8750 | **67,967.5** | **132.7** |
| spaCy NER (`en_core_web_lg`) | 0.7487 | 0.1532 | 0.2544 | 0.3494 | 0.1576 | 549.6 | 763.5 |
| Presidio (Default) | 0.9222 | 0.7054 | 0.7993 | 0.8597 | 0.7384 | 145.5 | 1,375.8 |
| **Presidio + Custom AZ** | 0.9228 | **0.9306** | **0.9267** | **0.9771** | **0.8755** | 157.0 | 1,378.5 |

### 2. Anonymization & Analytical Utility (500,000 rows | 2.5M field operations)

| Method | Time (s) | Throughput (rows/s) | Peak RAM (MB) | Unique Customers (Orig: 49,999) | Top-5 `GROUP BY` Match |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Redaction / Masking | **0.124** | **4,016,861** | **262.9** | 1 | No |
| **HMAC-SHA256 Pseudonymization** | 6.720 | 74,402 | 384.8 | **49,999 (100%)** | **Yes** |
| Synthetic Surrogate (Faker) | 2.987 | 167,367 | 379.6 | 500,000 | No |

## Figures

[figures/fig1_detection_f1.png]
[figures/fig2_detection_tradeoff.png]
[figures/fig3_anonymization.png]

## How to Reproduce

Tested on **Windows 11 (64-bit), Intel64 (6 phys / 12 log cores), 15.71 GB RAM, Python 3.13.3**.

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
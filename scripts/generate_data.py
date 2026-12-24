import csv
import json
import random
import string
import time
from pathlib import Path
from faker import Faker

SEED = 42
N_CLEAN_TEXTS = 2000        # Təmiz sərbəst mətn sayı
N_NOISY_TEXTS = 2000        # Çirkli / AZ-mixed mətn sayı
N_CUSTOMERS = 50_000        # Unikal müştəri sayı
N_STRUCTURED_ROWS = 500_000 # Cədvəl sətir sayı (~60 MB)

random.seed(SEED)
fake = Faker("en_US")
Faker.seed(SEED)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

AZ_FIRST_NAMES = [
    "Elvin", "Nihad", "Tural", "Orxan", "Kamran", "Rəşad", "Murad", "Fərid",
    "Leyla", "Aynur", "Nigar", "Günel", "Səbinə", "Ləman", "Aysel", "Fidan",
    "Emin", "Cavid", "Ramin", "Vüsal", "Nərmin", "Ülviyyə", "Zaur", "İlkin",
]
AZ_LAST_NAMES = [
    "Məmmədov", "Əliyev", "Həsənov", "Qurbanlı", "Hüseynov", "Rəhimov",
    "Məmmədova", "Əliyeva", "Həsənova", "Quliyeva", "İsmayılova", "Kərimova",
    "Cəfərov", "Babayev", "Qasımova", "Nəsirova", "Əhmədov", "Salmanova",
]
AZ_CITIES = ["Bakı", "Gəncə", "Sumqayıt", "Lənkəran", "Şəki", "Mingəçevir", "Naxçıvan", "Quba"]
AZ_PREFIXES = ["50", "51", "55", "70", "77", "99"]
EMAIL_DOMAINS = ["mail.az", "gmail.com", "box.az", "aztu.edu.az", "outlook.com"]
FIN_LETTERS = [c for c in string.ascii_uppercase if c not in ("I", "O")]
FIN_DIGITS = list(string.digits)


def gen_luhn_card() -> str:
    """Sürətli və Luhn yoxlamasından keçən 16 rəqəmli sintetik Visa kart nömrəsi."""
    digits = [4] + [random.randint(0, 9) for _ in range(14)]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    check_digit = (10 - (total % 10)) % 10
    digits.append(check_digit)
    return "".join(map(str, digits))


def gen_az_phone() -> str:
    prefix = random.choice(AZ_PREFIXES)
    p1 = f"{random.randint(100, 999)}"
    p2 = f"{random.randint(10, 99)}"
    p3 = f"{random.randint(10, 99)}"
    return random.choice([
        f"+994 {prefix} {p1} {p2} {p3}",
        f"+994-{prefix}-{p1}-{p2}-{p3}",
        f"+994{prefix}{p1}{p2}{p3}",
        f"0{prefix}-{p1}-{p2}-{p3}",
    ])


def gen_az_fin() -> str:
    chars = random.choices(FIN_LETTERS, k=3) + random.choices(FIN_DIGITS, k=4)
    random.shuffle(chars)
    return "".join(chars)


def gen_person(is_az: bool) -> str:
    if is_az:
        return f"{random.choice(AZ_FIRST_NAMES)} {random.choice(AZ_LAST_NAMES)}"
    return fake.name()


def build_annotated_record(rec_id: int, split: str) -> dict:
    is_az = (split == "noisy") or (random.random() < 0.35)
    entities_vals = {
        "PERSON": gen_person(is_az),
        "EMAIL_ADDRESS": f"client{rec_id}_{random.randint(10,99)}@{random.choice(EMAIL_DOMAINS)}",
        "PHONE_NUMBER": gen_az_phone(),
        "AZ_FIN": gen_az_fin(),
        "CREDIT_CARD": gen_luhn_card(),
    }

    if split == "clean":
        templates = [
            [
                ("TEXT", "Support ticket opened by "),
                ("PERSON", entities_vals["PERSON"]),
                ("TEXT", ". Contact email is "),
                ("EMAIL_ADDRESS", entities_vals["EMAIL_ADDRESS"]),
                ("TEXT", " and mobile phone "),
                ("PHONE_NUMBER", entities_vals["PHONE_NUMBER"]),
                ("TEXT", ". Identity FIN "),
                ("AZ_FIN", entities_vals["AZ_FIN"]),
                ("TEXT", " verified for card "),
                ("CREDIT_CARD", entities_vals["CREDIT_CARD"]),
                ("TEXT", "."),
            ],
            [
                ("TEXT", "Billing update requested by "),
                ("PERSON", entities_vals["PERSON"]),
                ("TEXT", " (FIN: "),
                ("AZ_FIN", entities_vals["AZ_FIN"]),
                ("TEXT", "). Please send invoice to "),
                ("EMAIL_ADDRESS", entities_vals["EMAIL_ADDRESS"]),
                ("TEXT", " or call "),
                ("PHONE_NUMBER", entities_vals["PHONE_NUMBER"]),
                ("TEXT", "."),
            ],
        ]
    else:
        templates = [
            [
                ("TEXT", "musteri "),
                ("PERSON", entities_vals["PERSON"]),
                ("TEXT", " zeng etdi nomre "),
                ("PHONE_NUMBER", entities_vals["PHONE_NUMBER"]),
                ("TEXT", " mail "),
                ("EMAIL_ADDRESS", entities_vals["EMAIL_ADDRESS"]),
                ("TEXT", " fin kodu "),
                ("AZ_FIN", entities_vals["AZ_FIN"]),
                ("TEXT", " kart "),
                ("CREDIT_CARD", entities_vals["CREDIT_CARD"]),
            ],
            [
                ("TEXT", "qeyd "),
                ("PERSON", entities_vals["PERSON"].lower()),
                ("TEXT", " odenis problemi tel "),
                ("PHONE_NUMBER", entities_vals["PHONE_NUMBER"]),
                ("TEXT", " email "),
                ("EMAIL_ADDRESS", entities_vals["EMAIL_ADDRESS"]),
                ("TEXT", " fin "),
                ("AZ_FIN", entities_vals["AZ_FIN"]),
            ],
        ]

    chosen = random.choice(templates)
    parts, spans = [], []
    cursor = 0

    for kind, val in chosen:
        parts.append(val)
        end = cursor + len(val)
        if kind != "TEXT":
            spans.append({"start": cursor, "end": end, "type": kind, "value": val})
        cursor = end

    return {"id": rec_id, "split": split, "text": "".join(parts), "entities": spans}


def generate_unstructured(n_clean: int, n_noisy: int) -> None:
    t0 = time.perf_counter()
    out_path = DATA_DIR / "unstructured_eval.jsonl"
    total_entities = 0
    with out_path.open("w", encoding="utf-8") as f:
        rec_id = 1
        for split, count in [("clean", n_clean), ("noisy", n_noisy)]:
            for _ in range(count):
                rec = build_annotated_record(rec_id, split)
                total_entities += len(rec["entities"])
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rec_id += 1
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[OK] {out_path}: {n_clean + n_noisy:,} mətn, {total_entities:,} PII entity ({size_mb:.2f} MB) | {time.perf_counter()-t0:.2f}s")


def generate_structured(n_customers: int, n_rows: int) -> None:
    t0 = time.perf_counter()
    customers = [
        (
            cid,
            gen_person(is_az=True),
            f"user{cid}@{random.choice(EMAIL_DOMAINS)}",
            gen_az_phone(),
            gen_az_fin(),
            gen_luhn_card(),
            random.choice(AZ_CITIES),
        )
        for cid in range(1, n_customers + 1)
    ]

    out_path = DATA_DIR / "structured_records.csv"
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "record_id", "customer_id", "full_name", "email",
            "phone_az", "fin_code", "card_number", "city", "amount_azn",
        ])
        for rid in range(1, n_rows + 1):
            c = customers[random.randint(0, n_customers - 1)]
            writer.writerow((rid, *c, round(random.uniform(5.0, 850.0), 2)))

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[OK] {out_path}: {n_rows:,} sətir, {n_customers:,} unikal müştəri ({size_mb:.2f} MB) | {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    generate_unstructured(N_CLEAN_TEXTS, N_NOISY_TEXTS)
    generate_structured(N_CUSTOMERS, N_STRUCTURED_ROWS)
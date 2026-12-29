
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation

FIELDS = [
    "vendor_name",
    "invoice_number",
    "date",
    "total_amount"
]

MONTH = (
    r"(?:January|February|March|April|May|June|"
    r"July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
)

DATE_PATTERN = re.compile(
    rf"\b(?:"
    rf"\d{{4}}[-/.]\d{{1,2}}[-/.]\d{{1,2}}"
    rf"|\d{{1,2}}[-/.]\d{{1,2}}[-/.]\d{{2,4}}"
    rf"|\d{{1,2}}\s+{MONTH}\s+\d{{4}}"
    rf"|{MONTH}\s+\d{{1,2}},?\s+\d{{4}}"
    rf")\b",
    re.IGNORECASE
)

AMOUNT_PATTERN = re.compile(
    r"(?<![\w.])"
    r"(?:USD|INR|EUR|GBP|Rs\.?|[$₹€£])?"
    r"\s*\d[\d,]*(?:\.\d{1,2})?"
    r"(?![\w.])",
    re.IGNORECASE
)

INVOICE_PATTERN = re.compile(
    r"\b(?:invoice|inv\.?|bill)\s*"
    r"(?:number|no\.?|num\.?|id|#)"
    r"\s*[:#-]?\s*"
    r"([A-Z0-9][A-Z0-9/_-]*)",
    re.IGNORECASE
)

TOTAL_LABEL = re.compile(
    r"\b(?:grand\s+total|invoice\s+total|"
    r"total\s+amount|amount\s+payable|"
    r"amount\s+due|net\s+payable|"
    r"balance\s+due|total)\b",
    re.IGNORECASE
)

EXCLUDED_TOTAL = re.compile(
    r"\b(?:subtotal|sub\s+total|"
    r"total\s+tax|total\s+quantity|"
    r"total\s+items|total\s+discount|"
    r"tax\s+total|discount\s+total)\b",
    re.IGNORECASE
)


def normalize_date(value):

    value = value.strip()
    value = re.sub(r"\bSept\b", "Sep", value,
                   flags=re.IGNORECASE)

    formats = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y.%m.%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y",
        "%d/%m/%y",
        "%d-%m-%y",
        "%d.%m.%y",
        "%d %B %Y",
        "%d %b %Y",
        "%B %d, %Y",
        "%b %d, %Y",
        "%B %d %Y",
        "%b %d %Y"
    ]

    for fmt in formats:
        try:
            return datetime.strptime(
                value, fmt
            ).date().isoformat()
        except ValueError:
            continue

    return ""


def normalize_amount(value):

    value = re.sub(
        r"[^\d.]", "", str(value)
    )

    try:
        amount = Decimal(value)

        if not amount.is_finite():
            return ""

        return f"{amount:.2f}"

    except InvalidOperation:
        return ""


def normalize(value, field):

    value = str(value or "").strip()

    if field == "date":
        return normalize_date(value)

    if field == "total_amount":
        return normalize_amount(value)

    if field == "invoice_number":
        return value.upper().strip()

    return " ".join(value.casefold().split())


def nearby_segments(line, lines):

    results = []

    for other in lines:

        if other is line:
            continue

        vertical_distance = abs(
            other["y"] - line["y"]
        )

        horizontal_distance = (
            other["x"] - line["x"]
        )

        same_row = (
            vertical_distance <= 0.025
            and horizontal_distance > 0
        )

        below = (
            0 < other["y"] - line["y"] <= 0.06
            and abs(horizontal_distance) <= 0.15
        )

        if same_row or below:

            distance = (
                vertical_distance * 3
                + abs(horizontal_distance)
            )

            results.append((distance, other))

    results.sort(key=lambda item: item[0])

    return [item[1] for item in results[:3]]


def extract_invoice_number(lines):

    candidates = []

    for line in lines:

        text = line["text"]

        match = INVOICE_PATTERN.search(text)

        if match:

            value = match.group(1)

            if any(c.isdigit() for c in value):
                candidates.append((1.0, value))

        label_only = re.fullmatch(
            r"(?:invoice|inv\.?|bill)\s*"
            r"(?:number|no\.?|id|#)?\s*[:#]?",
            text.strip(),
            re.IGNORECASE
        )

        if label_only:

            for other in nearby_segments(line, lines):

                value = other["text"].strip()

                if (
                    re.fullmatch(
                        r"[A-Z0-9][A-Z0-9/_-]*",
                        value,
                        re.IGNORECASE
                    )
                    and any(c.isdigit() for c in value)
                ):
                    candidates.append((0.8, value))

    if not candidates:
        return ""

    return max(candidates, key=lambda c: c[0])[1]


def extract_date(lines):

    candidates = []

    for line in lines:

        text = line["text"]
        lower = text.lower()

        matches = DATE_PATTERN.findall(text)

        for value in matches:

            normalized = normalize_date(value)

            if not normalized:
                continue

            score = 0.3

            if "date" in lower:
                score += 0.4

            if "invoice date" in lower:
                score += 0.3

            if "issue date" in lower:
                score += 0.3

            if "due" in lower:
                score -= 0.6

            score += (1 - line["y"]) * 0.1

            candidates.append((score, normalized))

        if "date" in lower and "due" not in lower:

            for other in nearby_segments(line, lines):

                for value in DATE_PATTERN.findall(
                    other["text"]
                ):

                    normalized = normalize_date(value)

                    if normalized:
                        candidates.append(
                            (0.65, normalized)
                        )

    if not candidates:
        return ""

    score, value = max(
        candidates, key=lambda c: c[0]
    )

    return value if score > 0 else ""


def extract_total(lines):

    candidates = []

    for line in lines:

        text = line["text"]

        if EXCLUDED_TOTAL.search(text):
            continue

        label = TOTAL_LABEL.search(text)

        if not label:
            continue

        lower = text.lower()

        score = 0.7

        if "grand total" in lower:
            score += 0.3

        if "invoice total" in lower:
            score += 0.3

        if "amount due" in lower:
            score += 0.1

        if "balance due" in lower:
            score -= 0.1

        score += line["y"] * 0.15

        after_label = text[label.end():]

        values = AMOUNT_PATTERN.findall(
            after_label
        )

        for value in values:

            normalized = normalize_amount(value)

            if normalized:
                candidates.append(
                    (score, normalized)
                )

        if not values:

            for other in nearby_segments(line, lines):

                value = other["text"].strip()

                if AMOUNT_PATTERN.fullmatch(value):

                    normalized = normalize_amount(value)

                    if normalized:
                        candidates.append(
                            (score - 0.1, normalized)
                        )

    if not candidates:
        return ""

    return max(candidates, key=lambda c: c[0])[1]


def extract_vendor(lines):

    candidates = []

    excluded = [
        "invoice", "receipt", "tax invoice",
        "bill to", "billed to", "ship to",
        "customer", "payment", "subtotal",
        "quantity", "description", "total",
        "date", "amount", "thank you",
        "bank account", "account number"
    ]

    company_words = [
        "technologies", "solutions", "limited",
        "ltd", "pvt", "inc", "corporation",
        "company", "services", "enterprise",
        "industries", "traders", "llc"
    ]

    for line in lines:

        text = line["text"].strip()
        lower = text.lower()

        explicit = re.match(
            r"^(?:vendor|seller|supplier|from)"
            r"\s*:\s*(.+)$",
            text,
            re.IGNORECASE
        )

        if explicit:
            candidates.append(
                (2.0, explicit.group(1).strip())
            )
            continue

        if line["y"] > 0.35:
            continue

        if any(word in lower for word in excluded):
            continue

        if DATE_PATTERN.search(text):
            continue

        if len(text) < 3:
            continue

        digit_ratio = sum(
            c.isdigit() for c in text
        ) / len(text)

        if digit_ratio > 0.15:
            continue

        score = 1 - line["y"]

        score += line.get("confidence", 0) * 0.2

        score += min(
            line.get("height", 0) * 5, 0.3
        )

        if any(word in lower for word in company_words):
            score += 0.4

        if text.isupper():
            score += 0.15

        if "@" in text or "www." in lower:
            score -= 1

        candidates.append((score, text))

    if not candidates:
        return ""

    score, value = max(
        candidates, key=lambda c: c[0]
    )

    return value if score > 0 else ""


def extract_fields(lines):

    return {
        "vendor_name": extract_vendor(lines),
        "invoice_number": extract_invoice_number(lines),
        "date": extract_date(lines),
        "total_amount": extract_total(lines)
    }

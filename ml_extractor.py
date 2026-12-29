
import re

from sklearn.feature_extraction import DictVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from field_extractor import (
    FIELDS,
    DATE_PATTERN,
    AMOUNT_PATTERN,
    INVOICE_PATTERN,
    normalize,
    nearby_segments
)


ID_PATTERN = re.compile(
    r"\b[A-Z0-9][A-Z0-9/_-]*\b",
    re.IGNORECASE
)

KEYWORDS = [
    "invoice", "number", "date", "total",
    "grand total", "subtotal", "tax",
    "amount", "due", "balance", "vendor",
    "seller", "supplier", "customer",
    "billed to", "bill to", "ship to",
    "account name", "payment", "bank",
    "technologies", "limited", "company",
    "description", "quantity", "price",
    "from", "services", "receipt"
]


def generate_candidates(lines):

    for i, line in enumerate(lines):

        text = line["text"].strip()

        if not text:
            continue

        values = {text}

        if ":" in text:
            values.add(
                text.split(":", 1)[1].strip()
            )

        values.update(
            DATE_PATTERN.findall(text)
        )

        values.update(
            AMOUNT_PATTERN.findall(text)
        )

        match = INVOICE_PATTERN.search(text)

        if match:
            values.add(match.group(1))

        for token in ID_PATTERN.findall(text):

            if any(c.isdigit() for c in token):
                values.add(token)

        previous = (
            lines[i - 1]["text"].lower()
            if i > 0 else ""
        )

        following = (
            lines[i + 1]["text"].lower()
            if i + 1 < len(lines) else ""
        )

        nearby = " ".join(
            item["text"].lower()
            for item in nearby_segments(line, lines)
        )

        left_context = " ".join(
            other["text"].lower()
            for other in lines
            if other["x"] < line["x"]
            and abs(other["y"] - line["y"]) < 0.025
        )

        lower = text.lower()

        for value in sorted(values):

            value = value.strip()

            if not value:
                continue

            length = len(value)

            features = {
                "x": float(line["x"]),
                "y": float(line["y"]),
                "width": float(line.get("width", 0)),
                "height": float(line.get("height", 0)),
                "confidence": float(
                    line.get("confidence", 0)
                ),
                "length": length,
                "word_count": len(value.split()),
                "digit_ratio": sum(
                    c.isdigit() for c in value
                ) / length,
                "alpha_ratio": sum(
                    c.isalpha() for c in value
                ) / length,
                "uppercase_ratio": sum(
                    c.isupper() for c in value
                ) / length,
                "whole_line": value == text,
                "contains_currency": any(
                    c in value for c in "$₹€£"
                ),
                "contains_hyphen": "-" in value,
                "contains_slash": "/" in value,
                "contains_decimal": "." in value,
                "is_date": bool(
                    DATE_PATTERN.fullmatch(value)
                ),
                "is_amount": bool(
                    AMOUNT_PATTERN.fullmatch(value)
                ),
                "top_region": line["y"] < 0.3,
                "bottom_region": line["y"] > 0.6,
                "right_region": line["x"] > 0.5,
                "relative_line": i / max(1, len(lines)),
                "after_colon": (
                    ":" in text
                    and value in text.split(":", 1)[1]
                )
            }

            position = lower.find(value.lower())

            prefix = (
                lower[:position]
                if position >= 0 else ""
            )

            for keyword in KEYWORDS:

                features[f"line_{keyword}"] = (
                    keyword in lower
                )

                features[f"prefix_{keyword}"] = (
                    keyword in prefix
                )

                features[f"prev_{keyword}"] = (
                    keyword in previous
                )

                features[f"next_{keyword}"] = (
                    keyword in following
                )

                features[f"near_{keyword}"] = (
                    keyword in nearby
                )

                features[f"left_{keyword}"] = (
                    keyword in left_context
                )

            yield value, features


def compatible(value, field):

    if field == "date":
        return bool(normalize(value, field))

    if field == "total_amount":
        return bool(
            AMOUNT_PATTERN.fullmatch(value)
            and normalize(value, field)
        )

    if field == "invoice_number":
        return (
            bool(ID_PATTERN.fullmatch(value))
            and any(c.isdigit() for c in value)
        )

    if field == "vendor_name":
        return (
            any(c.isalpha() for c in value)
            and not DATE_PATTERN.fullmatch(value)
            and not AMOUNT_PATTERN.fullmatch(value)
        )

    return False


def prepare_training_data(records):

    X = []
    y = []

    for lines, truth in records:

        for value, features in generate_candidates(lines):

            label = "other"

            for field in FIELDS:

                if not compatible(value, field):
                    continue

                actual = normalize(value, field)
                expected = normalize(
                    truth.get(field, ""), field
                )

                if actual and actual == expected:
                    label = field
                    break

            X.append(features)
            y.append(label)

    return X, y


def train_models(X, y):

    models = {
        "random_forest": make_pipeline(
            DictVectorizer(),
            RandomForestClassifier(
                n_estimators=150,
                max_depth=18,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=2
            )
        ),

        "logistic_regression": make_pipeline(
            DictVectorizer(),
            LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                random_state=42
            )
        )
    }

    for name, model in models.items():

        print(f"Training {name}...", flush=True)

        model.fit(X, y)

    return models


def predict_fields(model, lines, threshold=0.35):

    candidates = list(generate_candidates(lines))

    output = dict.fromkeys(FIELDS, "")
    confidence = dict.fromkeys(FIELDS, 0.0)

    if not candidates:
        return output, confidence

    probabilities = model.predict_proba(
        [features for _, features in candidates]
    )

    classes = list(model.classes_)

    for field in FIELDS:

        if field not in classes:
            continue

        column = classes.index(field)

        ranked = sorted(
            range(len(candidates)),
            key=lambda i: probabilities[i, column],
            reverse=True
        )

        for index in ranked:

            value = candidates[index][0]

            if not compatible(value, field):
                continue

            score = float(
                probabilities[index, column]
            )

            if score < threshold:
                break

            if field in ("date", "total_amount"):
                value = normalize(value, field)

            output[field] = value
            confidence[field] = round(score, 4)

            break

    return output, confidence


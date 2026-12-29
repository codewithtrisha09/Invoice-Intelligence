
import json
import time
from pathlib import Path
from collections import Counter

import joblib

from core import baseline

from field_extractor import (
    FIELDS,
    normalize,
    extract_fields
)

from ml_extractor import (
    prepare_training_data,
    train_models,
    predict_fields
)


ROOT = Path("dataset_v3")


def load_records():

    manifest = json.loads(
        (ROOT / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    records = []

    for row in manifest:

        cache_path = (
            ROOT / "ocr_cache"
            / (Path(row["image"]).stem + ".json")
        )

        if not cache_path.exists():

            raise FileNotFoundError(
                f"Missing OCR cache: {cache_path}"
            )

        lines = json.loads(
            cache_path.read_text(encoding="utf-8")
        )

        records.append({
            **row,
            "lines": lines
        })

    return records


def evaluate(records, predictor):

    counts = {
        field: [0, 0, 0]
        for field in FIELDS
    }

    exact_matches = 0
    total_fields = 0
    correct_fields = 0

    start = time.perf_counter()

    for record in records:

        prediction = predictor(record["lines"])
        all_correct = True

        for field in FIELDS:

            actual = normalize(
                prediction.get(field, ""), field
            )

            expected = normalize(
                record["truth"][field], field
            )

            correct = bool(actual) and actual == expected

            counts[field][0] += int(correct)

            counts[field][1] += int(
                bool(actual) and actual != expected
            )

            counts[field][2] += int(
                bool(expected) and actual != expected
            )

            correct_fields += int(correct)
            total_fields += 1

            all_correct = all_correct and correct

        exact_matches += int(all_correct)

    report = {}

    for field, (tp, fp, fn) in counts.items():

        report[field] = {
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "tp": tp,
            "fp": fp,
            "fn": fn
        }

    report["macro_f1"] = sum(
        report[field]["f1"]
        for field in FIELDS
    ) / len(FIELDS)

    report["field_accuracy"] = (
        correct_fields / max(1, total_fields)
    )

    report["exact_match_accuracy"] = (
        exact_matches / max(1, len(records))
    )

    report["documents"] = len(records)

    report["inference_seconds_per_document"] = (
        time.perf_counter() - start
    ) / max(1, len(records))

    return report


def print_report(report):

    print("\n" + "=" * 85)
    print("FINAL HELD-OUT BENCHMARK")
    print("=" * 85)

    print(
        f"{'Method':24}"
        f"{'Vendor':>10}"
        f"{'Invoice':>10}"
        f"{'Date':>10}"
        f"{'Total':>10}"
        f"{'Macro F1':>12}"
    )

    print("-" * 85)

    for name, result in report.items():

        print(
            f"{name:24}"
            f"{result['vendor_name']['f1']:10.4f}"
            f"{result['invoice_number']['f1']:10.4f}"
            f"{result['date']['f1']:10.4f}"
            f"{result['total_amount']['f1']:10.4f}"
            f"{result['macro_f1']:12.4f}"
        )


def main():

    records = load_records()

    train_records = [
        row for row in records
        if row["split"] == "train"
    ]

    test_records = [
        row for row in records
        if row["split"] == "test"
    ]

    train_groups = {
        row["group"] for row in train_records
    }

    test_groups = {
        row["group"] for row in test_records
    }

    train_layouts = {
        row["layout"] for row in train_records
    }

    test_layouts = {
        row["layout"] for row in test_records
    }

    assert train_records and test_records

    assert not train_groups.intersection(test_groups), (
        "Vendor group leakage detected"
    )

    assert not train_layouts.intersection(test_layouts), (
        "Layout leakage detected"
    )

    print("\nDATASET VERIFICATION")
    print("-" * 50)

    print("Total invoices:", len(records))
    print("Training invoices:", len(train_records))
    print("Testing invoices:", len(test_records))
    print("Training vendor groups:", len(train_groups))
    print("Testing vendor groups:", len(test_groups))
    print("Training layouts:", sorted(train_layouts))
    print("Testing layouts:", sorted(test_layouts))
    print("Vendor group leakage: NONE")
    print("Layout leakage: NONE")
    print("OCR cache reused: YES")

    X, y = prepare_training_data([
        (row["lines"], row["truth"])
        for row in train_records
    ])

    print("\nTRAINING CANDIDATES")
    print("-" * 50)

    print("Total candidates:", len(X))

    for label, count in Counter(y).items():
        print(f"{label}: {count}")

    assert set(FIELDS).issubset(set(y)), (
        "Some fields have no positive training examples"
    )

    start = time.perf_counter()

    models = train_models(X, y)

    print(
        "\nTraining time:",
        round(time.perf_counter() - start, 3),
        "seconds"
    )

    # Primary model fixed before test evaluation.
    joblib.dump(
        models["random_forest"],
        "model.joblib"
    )

    joblib.dump(
        models["logistic_regression"],
        "logistic_model.joblib"
    )

    predictors = {
        "regex": baseline,
        "enhanced_rules": extract_fields,
        "random_forest": lambda lines: predict_fields(
            models["random_forest"], lines
        )[0],
        "logistic_regression": lambda lines: predict_fields(
            models["logistic_regression"], lines
        )[0]
    }

    report = {
        name: evaluate(test_records, predictor)
        for name, predictor in predictors.items()
    }

    print_report(report)

    distortion_report = {}

    print("\nDISTORTION-SPECIFIC EVALUATION")
    print("-" * 65)

    distortions = sorted({
        row["distortion"]
        for row in test_records
    })

    for distortion in distortions:

        subset = [
            row for row in test_records
            if row["distortion"] == distortion
        ]

        distortion_report[distortion] = {
            name: evaluate(subset, predictor)
            for name, predictor in predictors.items()
        }

        print(
            f"{distortion:18}"
            f" N={len(subset)}"
            f" | Regex: "
            f"{distortion_report[distortion]['regex']['macro_f1']:.4f}"
            f" | RF: "
            f"{distortion_report[distortion]['random_forest']['macro_f1']:.4f}"
        )

    improvement = (
        report["random_forest"]["macro_f1"]
        - report["regex"]["macro_f1"]
    )

    print("\nFINAL RESULTS")
    print("-" * 50)

    print(
        "Random Forest macro F1:",
        round(report["random_forest"]["macro_f1"], 4)
    )

    print(
        "Regex macro F1:",
        round(report["regex"]["macro_f1"], 4)
    )

    print(
        "Absolute improvement:",
        f"{improvement * 100:+.2f} percentage points"
    )

    print(
        "Exact document match:",
        f"{report['random_forest']['exact_match_accuracy']:.2%}"
    )

    print(
        "ML outperforms regex:",
        "YES" if improvement > 0 else "NO"
    )

    final_report = {
        "dataset": {
            "total": len(records),
            "train": len(train_records),
            "test": len(test_records)
        },
        "primary_model": "random_forest",
        "overall": report,
        "by_distortion": distortion_report
    }

    Path("final_metrics.json").write_text(
        json.dumps(final_report, indent=2),
        encoding="utf-8"
    )

    print("\nFILES SAVED")
    print("-" * 50)
    print("model.joblib")
    print("logistic_model.joblib")
    print("final_metrics.json")

    print("\nTraining and evaluation completed.")


if __name__ == "__main__":
    main()


import json
import time
from pathlib import Path
from collections import Counter

import cv2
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

from train_final import evaluate, print_report
from ocr_engine import run_ocr


ROOT = Path("dataset_diverse")
REAL_ROOT = Path("real_invoices")
OUTPUT = Path("experiment_2")

OUTPUT.mkdir(exist_ok=True)


def load_synthetic():

    manifest = json.loads(
        (ROOT / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    records = []

    for row in manifest:

        cache = (
            ROOT / "ocr_cache"
            / (Path(row["image"]).stem + ".json")
        )

        if not cache.exists():
            raise FileNotFoundError(cache)

        records.append({
            **row,
            "lines": json.loads(
                cache.read_text(encoding="utf-8")
            )
        })

    return records


def load_external():

    manifest = json.loads(
        (REAL_ROOT / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    cache_dir = REAL_ROOT / "ocr_cache"
    cache_dir.mkdir(exist_ok=True)

    records = []

    for row in manifest:

        cache = (
            cache_dir
            / (Path(row["image"]).stem + ".json")
        )

        if cache.exists():

            lines = json.loads(
                cache.read_text(encoding="utf-8")
            )

        else:

            image = cv2.imread(
                str(REAL_ROOT / row["image"])
            )

            if image is None:
                raise ValueError(
                    f"Cannot read {row['image']}"
                )

            lines = run_ocr(image)["lines"]

            temporary = cache.with_suffix(".tmp")

            temporary.write_text(
                json.dumps(lines),
                encoding="utf-8"
            )

            temporary.replace(cache)

        records.append({
            **row,
            "lines": lines
        })

        print(
            "External OCR ready:",
            row["image"],
            flush=True
        )

    return records


def hybrid_predict(model, lines):

    ml, scores = predict_fields(
        model, lines, threshold=0.35
    )

    rules = extract_fields(lines)

    output = {}

    for field in FIELDS:

        ml_value = ml.get(field, "")
        rule_value = rules.get(field, "")

        score = scores.get(field, 0)

        if (
            ml_value
            and rule_value
            and normalize(ml_value, field)
            == normalize(rule_value, field)
        ):

            output[field] = ml_value

        elif ml_value and score >= 0.80:

            output[field] = ml_value

        elif rule_value:

            output[field] = rule_value

        elif ml_value and score >= 0.60:

            output[field] = ml_value

        else:

            output[field] = ""

    return output


def evaluate_all(records, predictors):

    return {
        name: evaluate(records, predictor)
        for name, predictor in predictors.items()
    }


def show_predictions(records, predictors):

    for row in records:

        print("\n" + "=" * 65)
        print("INVOICE:", row["image"])
        print("TYPE:", row.get("document_type", "synthetic"))
        print("GROUND TRUTH:")

        print(json.dumps(
            row["truth"], indent=2
        ))

        for name, predictor in predictors.items():

            prediction = predictor(row["lines"])

            print(f"\n{name}:")

            print(json.dumps(
                prediction, indent=2
            ))


def missing_field_report(records, predictors):

    report = {}

    for name, predictor in predictors.items():

        absent = 0
        correctly_empty = 0

        for row in records:

            prediction = predictor(row["lines"])

            for field in FIELDS:

                truth = normalize(
                    row["truth"].get(field, ""),
                    field
                )

                if not truth:

                    absent += 1

                    predicted = normalize(
                        prediction.get(field, ""),
                        field
                    )

                    correctly_empty += int(
                        not predicted
                    )

        report[name] = {
            "absent_fields": absent,
            "correctly_empty": correctly_empty,
            "false_fill_count": absent - correctly_empty,
            "missing_field_accuracy": (
                correctly_empty / max(1, absent)
            )
        }

    return report


def main():

    records = load_synthetic()

    train = [
        r for r in records
        if r["split"] == "train"
    ]

    test = [
        r for r in records
        if r["split"] == "test"
    ]

    train_groups = {
        r["group"] for r in train
    }

    test_groups = {
        r["group"] for r in test
    }

    assert train and test

    assert not (
        train_groups & test_groups
    ), "Vendor group leakage"

    print("\nDATASET VERIFICATION")
    print("=" * 60)

    print("Total:", len(records))
    print("Training:", len(train))
    print("Testing:", len(test))
    print("Vendor group leakage: NONE")
    print("OCR cache reused: YES")
    print("Layout configurations shared: YES")

    X, y = prepare_training_data([
        (r["lines"], r["truth"])
        for r in train
    ])

    print("\nTRAINING CANDIDATES")
    print("=" * 60)

    print("Total:", len(X))

    for label, count in Counter(y).items():
        print(label, count)

    assert set(FIELDS).issubset(set(y))

    start = time.perf_counter()

    models = train_models(X, y)

    print(
        "Training time:",
        round(time.perf_counter() - start, 3),
        "seconds"
    )

    rf = models["random_forest"]
    lr = models["logistic_regression"]

    joblib.dump(
        rf, OUTPUT / "model.joblib"
    )

    joblib.dump(
        lr, OUTPUT / "logistic_model.joblib"
    )

    old_rf = joblib.load(
        "experiment_1/model.joblib"
    )

    predictors = {

        "regex": baseline,

        "enhanced_rules": extract_fields,

        "experiment_1_rf": lambda lines:
            predict_fields(old_rf, lines)[0],

        "experiment_2_rf": lambda lines:
            predict_fields(rf, lines)[0],

        "experiment_2_lr": lambda lines:
            predict_fields(lr, lines)[0],

        "hybrid": lambda lines:
            hybrid_predict(rf, lines)
    }

    print("\nSYNTHETIC HELD-OUT RESULTS")

    synthetic_report = evaluate_all(
        test, predictors
    )

    print_report(synthetic_report)

    distortion_report = {}

    for kind in sorted({
        r["distortion"] for r in test
    }):

        subset = [
            r for r in test
            if r["distortion"] == kind
        ]

        distortion_report[kind] = (
            evaluate_all(subset, predictors)
        )

    print("\nDISTORTION PERFORMANCE")
    print("=" * 60)

    for kind, methods in distortion_report.items():

        print(
            f"{kind:18} "
            f"RF: "
            f"{methods['experiment_2_rf']['macro_f1']:.4f}"
            f" | Hybrid: "
            f"{methods['hybrid']['macro_f1']:.4f}"
        )

    print("\nEXTERNAL INVOICE EVALUATION")
    print("=" * 60)

    external = load_external()

    development = [
        r for r in external
        if r["split"] == "dev"
    ]

    external_test = [
        r for r in external
        if r["split"] == "test"
    ]

    completed = [
        r for r in external_test
        if r["document_type"] == "completed_sample"
    ]

    incomplete = [
        r for r in external_test
        if r["document_type"] == "incomplete_template"
    ]

    external_report = evaluate_all(
        external_test, predictors
    )

    completed_report = evaluate_all(
        completed, predictors
    )

    incomplete_report = evaluate_all(
        incomplete, predictors
    )

    print("\nCOMPLETED EXTERNAL INVOICES")

    print_report(completed_report)

    print("\nALL EXTERNAL TEST SAMPLES")

    print_report(external_report)

    missing_report = missing_field_report(
        incomplete, predictors
    )

    print("\nMISSING FIELD DETECTION")

    print(json.dumps(
        missing_report, indent=2
    ))

    print("\nDEVELOPMENT INVOICE PREDICTIONS")

    show_predictions(
        development,
        {
            "experiment_1_rf":
                predictors["experiment_1_rf"],
            "experiment_2_rf":
                predictors["experiment_2_rf"],
            "hybrid":
                predictors["hybrid"]
        }
    )

    predictions = []

    for row in external_test:

        predictions.append({
            "image": row["image"],
            "document_type": row["document_type"],
            "truth": row["truth"],
            "predictions": {
                name: predictor(row["lines"])
                for name, predictor
                in predictors.items()
            }
        })

    report = {
        "dataset": {
            "total": len(records),
            "train": len(train),
            "test": len(test),
            "external_test": len(external_test),
            "completed_external": len(completed),
            "incomplete_external": len(incomplete)
        },
        "primary_model": "experiment_2_rf",
        "overall": synthetic_report,
        "by_distortion": distortion_report,
        "external": external_report,
        "external_completed": completed_report,
        "external_incomplete": incomplete_report,
        "missing_field_detection": missing_report,
        "external_predictions": predictions
    }

    (OUTPUT / "final_metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nEXPERIMENT 2 COMPLETED")
    print("=" * 60)

    print("Saved:")
    print("experiment_2/model.joblib")
    print("experiment_2/logistic_model.joblib")
    print("experiment_2/final_metrics.json")

    print("Experiment 1 preserved.")


if __name__ == "__main__":
    main()

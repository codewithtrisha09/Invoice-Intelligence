
import cv2
import numpy as np

from ocr_engine import run_ocr


image = np.full(
    (900, 800, 3), 255, dtype=np.uint8
)

texts = [
    "EXAMPLE TECHNOLOGIES",
    "INVOICE",
    "Invoice No: INV-2026-001",
    "Date: 29 December 2026",
    "Subtotal: $900",
    "Tax: $90",
    "Total: $990"
]

for i, text in enumerate(texts):

    cv2.putText(
        image,
        text,
        (40, 80 + i * 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 0),
        2
    )

cv2.imwrite("test_invoice.png", image)

result = run_ocr(image)

print("\nOCR EXPERIMENTS")
print("-" * 50)

for experiment in result["experiments"]:
    print(experiment)

print("\nSELECTED CONFIGURATION")
print("-" * 50)

for key in [
    "selected_variant",
    "selected_psm",
    "ocr_score",
    "word_count",
    "line_count",
    "runtime_seconds"
]:
    print(f"{key}: {result[key]}")

print("\nEXTRACTED TEXT")
print("-" * 50)

print(result["text"])

assert result["word_count"] > 0
assert result["line_count"] > 0

print("\nCONTENT CHECKS")
print("-" * 50)

expected = [
    "EXAMPLE TECHNOLOGIES",
    "INV-2026-001",
    "29 December 2026",
    "990"
]

for value in expected:

    found = value.lower() in result["text"].lower()

    print(
        f"{value}: "
        f"{'PASSED' if found else 'FAILED'}"
    )

cv2.imwrite(
    "test_ocr_selected.png",
    result["image"]
)

print("\nOCR smoke test completed.")

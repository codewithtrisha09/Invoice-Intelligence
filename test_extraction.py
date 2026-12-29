
import json
import cv2

from ocr_engine import run_ocr
from field_extractor import (
    extract_fields,
    normalize
)


image = cv2.imread("test_invoice.png")

if image is None:
    raise FileNotFoundError(
        "Run test_ocr.py first."
    )

result = run_ocr(image)

predicted = extract_fields(result["lines"])

expected = {
    "vendor_name": "EXAMPLE TECHNOLOGIES",
    "invoice_number": "INV-2026-001",
    "date": "2026-12-29",
    "total_amount": "990.00"
}

print("\nEXTRACTED JSON")
print("-" * 50)
print(json.dumps(predicted, indent=4))

print("\nFIELD VALIDATION")
print("-" * 50)

passed = 0

for field, expected_value in expected.items():

    actual = predicted.get(field, "")

    correct = (
        normalize(actual, field)
        == normalize(expected_value, field)
    )

    passed += int(correct)

    print(
        f"{field}: "
        f"{'PASSED' if correct else 'FAILED'}"
    )

    print(f"  Expected: {expected_value}")
    print(f"  Predicted: {actual}")

print("\nSUMMARY")
print("-" * 50)

print(f"Correct fields: {passed}/4")
print(f"Field accuracy: {passed / 4:.2%}")
print(f"OCR runtime: {result['runtime_seconds']}s")

assert passed == 4, "Field extraction test failed"

print("\nAll field extraction tests passed.")


import cv2
import numpy as np

from preprocessing import generate_variants

image = np.full(
    (800, 600, 3), 255, dtype=np.uint8
)

texts = [
    "INVOICE",
    "Vendor: Example Technologies",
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
        (30, 80 + i * 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2
    )

variants, metadata = generate_variants(image)

print("\nIMAGE QUALITY REPORT")
print("-" * 40)

for key, value in metadata.items():
    print(f"{key}: {value}")

print("\nPREPROCESSING TEST")
print("-" * 40)

for name, result in variants.items():
    assert result is not None
    assert result.size > 0
    assert result.ndim == 2
    assert result.dtype == np.uint8

    cv2.imwrite(f"test_{name}.png", result)

    print(f"{name}: PASSED | Shape: {result.shape}")

print("\nAll preprocessing smoke tests passed.")

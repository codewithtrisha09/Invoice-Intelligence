
import argparse
import json
import random
from pathlib import Path
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP

import cv2
import numpy as np


# ==================================================
# DATASET CONFIGURATION
# ==================================================

VENDORS = [
    "Aarav Mehta",
    "Olivia Bennett",
    "Bluebird Studio",
    "Summit Repair Inc.",
    "Greenleaf Services",
    "Arjun Enterprises",
    "Metro Supplies",
    "Priya Sharma",
    "Cobalt Digital",
    "Oakwood Traders",
    "Horizon Design",
    "Daniel Morgan",
    "Silverline LLC",
    "Vertex Solutions",
    "Meera Kapoor",
    "Urban Retail",
    "Redwood Consulting",
    "Pacific Goods",
    "Nexus Industries",
    "Luna Creative"
]

CUSTOMERS = [
    "Alex Parker",
    "Riya Singh",
    "Morgan Retail",
    "Taylor Brooks",
    "Sam Wilson",
    "Ananya Rao"
]

PRODUCTS = [
    "Office supplies",
    "Design services",
    "Cotton shirt",
    "Maintenance",
    "Consultation",
    "Computer accessories",
    "Cleaning service",
    "Printing",
    "Installation",
    "Furniture"
]

DISTORTIONS = [
    "clean",
    "rotation",
    "shadow",
    "low_contrast",
    "noise",
    "perspective",
    "combined",
    "blur"
]

DATE_FORMATS = [
    "%d/%m/%Y",
    "%Y-%m-%d",
    "%d %B %Y",
    "%b %d, %Y",
    "%d-%m-%Y"
]

WIDTH = 850
HEIGHT = 1100
SEED = 2026


# ==================================================
# IMAGE AUGMENTATION
# ==================================================

def apply_distortion(im, kind, rng, nr):

    h, w = im.shape[:2]

    if kind in ("rotation", "combined"):

        angle = rng.choice([-7, -4, 4, 7])

        matrix = cv2.getRotationMatrix2D(
            (w / 2, h / 2),
            angle,
            0.90
        )

        im = cv2.warpAffine(
            im,
            matrix,
            (w, h),
            borderValue=(255, 255, 255)
        )

    if kind in ("shadow", "combined"):

        shadow = np.linspace(
            0.50, 1.0, w,
            dtype=np.float32
        )[None, :, None]

        if rng.random() < 0.5:
            shadow = shadow[:, ::-1, :]

        im = np.clip(
            im.astype(np.float32) * shadow,
            0, 255
        ).astype(np.uint8)

    if kind == "low_contrast":

        im = cv2.convertScaleAbs(
            im,
            alpha=0.45,
            beta=125
        )

    if kind in ("noise", "combined"):

        noise = nr.normal(
            0, 7, im.shape
        ).astype(np.float32)

        im = np.clip(
            im.astype(np.float32) + noise,
            0, 255
        ).astype(np.uint8)

    if kind == "blur":

        im = cv2.GaussianBlur(
            im, (3, 3), 0
        )

    if kind == "perspective":

        source = np.float32([
            [0, 0],
            [w - 1, 0],
            [w - 1, h - 1],
            [0, h - 1]
        ])

        destination = np.float32([
            [25, 35],
            [w - 35, 0],
            [w - 10, h - 40],
            [0, h - 1]
        ])

        matrix = cv2.getPerspectiveTransform(
            source, destination
        )

        im = cv2.warpPerspective(
            im,
            matrix,
            (w, h),
            borderValue=(220, 220, 220)
        )

    return im


# ==================================================
# DATASET GENERATION
# ==================================================

def generate(count, root):

    if count < 20:
        raise ValueError(
            "Generate at least 20 invoices "
            "to include all vendor groups."
        )

    root.mkdir(
        parents=True,
        exist_ok=True
    )

    cache = root / "ocr_cache"

    if cache.exists() and any(cache.glob("*.json")):

        raise RuntimeError(
            "Existing OCR checkpoints detected. "
            "Use the existing dataset or choose "
            "a different --output folder."
        )

    rng = random.Random(SEED)
    nr = np.random.default_rng(SEED)

    records = []

    print("\nGENERATING DIVERSE INVOICES")
    print("=" * 55)

    for i in range(count):

        # ------------------------------------------
        # Vendor, customer and layout
        # ------------------------------------------

        group = i % len(VENDORS)

        layout = (
            i // len(VENDORS)
        ) % 8

        vendor = VENDORS[group]

        customer = rng.choice(CUSTOMERS)

        number = rng.choice([
            f"INV-{i + 1000}",
            f"{i + 12345}",
            f"US-{i + 1:03}",
            f"2026/{i + 1:04}",
            f"BILL-{i + 100}",
            f"{i + 1000}-{i + 15000}"
        ])

        issued = date(2022, 1, 1) + timedelta(
            days=rng.randint(0, 1800)
        )

        due = issued + timedelta(days=30)

        date_format = rng.choice(DATE_FORMATS)

        currency = rng.choice([
            "$", "USD ", "Rs. "
        ])

        # ------------------------------------------
        # Financial calculations
        # ------------------------------------------

        items = []

        for _ in range(rng.randint(2, 4)):

            quantity = rng.randint(1, 5)

            price = Decimal(
                rng.randint(20, 500)
            )

            amount = price * quantity

            items.append((
                rng.choice(PRODUCTS),
                quantity,
                price,
                amount
            ))

        subtotal = sum(
            (item[3] for item in items),
            Decimal("0.00")
        )

        discount = min(
            subtotal,
            Decimal(
                rng.choice([0, 10, 20, 50])
            )
        )

        taxable_amount = subtotal - discount

        tax_rate = Decimal(
            rng.choice([
                "0.05",
                "0.10",
                "0.18"
            ])
        )

        tax = (
            taxable_amount * tax_rate
        ).quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP
        )

        total = taxable_amount + tax

        truth = {
            "vendor_name": vendor,
            "invoice_number": number,
            "date": issued.isoformat(),
            "total_amount": f"{total:.2f}"
        }

        # ------------------------------------------
        # Create document canvas
        # ------------------------------------------

        im = np.full(
            (HEIGHT, WIDTH, 3),
            255,
            dtype=np.uint8
        )

        font = rng.choice([
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_COMPLEX
        ])

        def text(
            t,
            x,
            y,
            size=0.65,
            color=(20, 20, 20),
            thickness=1,
            max_width=None
        ):

            t = str(t)

            available_width = (
                im.shape[1] - x - 15
            )

            if max_width is not None:

                available_width = min(
                    available_width,
                    max_width
                )

            if available_width <= 0:
                raise ValueError(
                    f"Invalid text position: {x}"
                )

            text_width = cv2.getTextSize(
                t,
                font,
                size,
                thickness
            )[0][0]

            if text_width > available_width:

                size *= (
                    available_width / text_width
                ) * 0.97

            cv2.putText(
                im,
                t,
                (x, y),
                font,
                size,
                color,
                thickness,
                cv2.LINE_AA
            )

        def money(value):

            return f"{currency}{value:,.2f}"

        # ------------------------------------------
        # Header styling
        # ------------------------------------------

        colored = layout in (1, 3, 5, 7)

        header_colors = [
            (130, 75, 25),
            (70, 100, 30),
            (100, 40, 100),
            (45, 45, 45)
        ]

        if colored:

            cv2.rectangle(
                im,
                (0, 0),
                (WIDTH - 1, 125),
                header_colors[layout // 2],
                -1
            )

        header_color = (
            (255, 255, 255)
            if colored
            else (20, 20, 20)
        )

        seller_footer = layout in (2, 6)

        text(
            "INVOICE",
            550, 65,
            1.2,
            header_color,
            2,
            max_width=280
        )

        if not seller_footer:

            text(
                vendor,
                35, 65,
                0.85,
                header_color,
                2,
                max_width=470
            )

        # ------------------------------------------
        # Customer information
        # ------------------------------------------

        text(
            "Bill To:",
            35, 180,
            max_width=300
        )

        text(
            customer,
            35, 210,
            0.75,
            max_width=300
        )

        text(
            "42 Market Street",
            35, 240,
            max_width=300
        )

        # ------------------------------------------
        # Invoice metadata
        # ------------------------------------------

        label_x = (
            440 if layout % 2 else 390
        )

        invoice_label = rng.choice([
            "Invoice No:",
            "Invoice #",
            "Invoice Number:",
            "Bill No:"
        ])

        text(
            invoice_label,
            label_x, 180,
            0.55,
            max_width=620 - label_x
        )

        text(
            number,
            630, 180,
            0.60,
            max_width=205
        )

        text(
            "Invoice Date:",
            label_x, 225,
            0.55,
            max_width=590 - label_x
        )

        text(
            issued.strftime(date_format),
            600, 225,
            0.55,
            max_width=235
        )

        text(
            "Due Date:",
            label_x, 265,
            0.55,
            max_width=590 - label_x
        )

        text(
            due.strftime(date_format),
            600, 265,
            0.55,
            max_width=235
        )

        # ------------------------------------------
        # Item table
        # ------------------------------------------

        cv2.line(
            im,
            (30, 315),
            (820, 315),
            (100, 100, 100),
            2
        )

        if colored:

            cv2.rectangle(
                im,
                (30, 325),
                (820, 365),
                (230, 230, 230),
                -1
            )

        text(
            "Description",
            35, 350,
            max_width=360
        )

        text(
            "Qty",
            420, 350,
            max_width=90
        )

        text(
            "Rate",
            530, 350,
            max_width=140
        )

        text(
            "Amount",
            690, 350,
            max_width=135
        )

        y = 405

        for name, qty, price, amount in items:

            text(
                name,
                35, y,
                max_width=365
            )

            text(
                qty,
                430, y,
                max_width=80
            )

            text(
                f"{price:.2f}",
                530, y,
                max_width=140
            )

            text(
                f"{amount:.2f}",
                690, y,
                max_width=135
            )

            cv2.line(
                im,
                (30, y + 15),
                (820, y + 15),
                (200, 200, 200),
                1
            )

            y += 55

        # ------------------------------------------
        # Financial summary
        # ------------------------------------------

        text(
            "Subtotal",
            470, 680,
            max_width=155
        )

        text(
            money(subtotal),
            640, 680,
            max_width=195
        )

        text(
            "Discount",
            470, 720,
            max_width=155
        )

        text(
            money(discount),
            640, 720,
            max_width=195
        )

        text(
            f"Tax ({tax_rate * 100:.0f}%)",
            470, 760,
            max_width=155
        )

        text(
            money(tax),
            640, 760,
            max_width=195
        )

        # ------------------------------------------
        # Grand total
        # ------------------------------------------

        if layout % 2:

            cv2.rectangle(
                im,
                (450, 790),
                (835, 845),
                (30, 30, 30),
                -1
            )

            total_color = (255, 255, 255)

        else:

            total_color = (20, 20, 20)

        total_label = rng.choice([
            "Total",
            "Grand Total",
            "Amount Due",
            "Invoice Total"
        ])

        text(
            total_label,
            460, 825,
            0.65,
            total_color,
            2,
            max_width=165
        )

        text(
            money(total),
            640, 825,
            0.65,
            total_color,
            2,
            max_width=185
        )

        # ------------------------------------------
        # Seller and payment information
        # ------------------------------------------

        text(
            "Payment Information",
            35, 920,
            max_width=400
        )

        text(
            "Account Name: " + vendor,
            35, 955,
            max_width=780
        )

        if seller_footer:

            text(
                vendor,
                530, 1020,
                0.85,
                (20, 20, 20),
                2,
                max_width=305
            )

        # ------------------------------------------
        # Balanced distortion assignment
        # ------------------------------------------

        kind = DISTORTIONS[
            (
                i // len(VENDORS) + group
            ) % len(DISTORTIONS)
        ]

        im = apply_distortion(
            im, kind, rng, nr
        )

        # ------------------------------------------
        # Save image and ground truth
        # ------------------------------------------

        filename = f"invoice_{i:05}.png"

        image_path = root / filename

        success = cv2.imwrite(
            str(image_path),
            im,
            [
                cv2.IMWRITE_PNG_COMPRESSION,
                3
            ]
        )

        if not success:

            raise IOError(
                f"Failed to save {image_path}"
            )

        records.append({
            "image": filename,
            "group": group,
            "layout": layout,
            "split": (
                "test"
                if group >= 15
                else "train"
            ),
            "distortion": kind,
            "truth": truth
        })

        if (
            (i + 1) % 20 == 0
            or i + 1 == count
        ):

            print(
                f"Generated {i + 1}/{count}",
                flush=True
            )

    # ==================================================
    # SAVE MANIFEST
    # ==================================================

    manifest_path = root / "manifest.json"

    manifest_path.write_text(
        json.dumps(
            records,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # ==================================================
    # DATASET VERIFICATION
    # ==================================================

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

    assert not train_groups.intersection(
        test_groups
    ), "Vendor group leakage detected"

    assert len(records) == count

    assert len({
        r["image"] for r in records
    }) == count

    print("\nDATASET SUMMARY")
    print("=" * 55)

    print("Dataset generated:", len(records))
    print("Training:", len(train))
    print("Testing:", len(test))

    print(
        "Training vendor groups:",
        len(train_groups)
    )

    print(
        "Testing vendor groups:",
        len(test_groups)
    )

    print("Vendor group leakage: NONE")

    print(
        "Layout configurations:",
        len({
            r["layout"] for r in records
        })
    )

    print("\nDISTORTION DISTRIBUTION")
    print("-" * 55)

    print(
        f"{'Condition':20}"
        f"{'Train':>10}"
        f"{'Test':>10}"
    )

    for kind in DISTORTIONS:

        train_count = sum(
            r["distortion"] == kind
            for r in train
        )

        test_count = sum(
            r["distortion"] == kind
            for r in test
        )

        print(
            f"{kind:20}"
            f"{train_count:10}"
            f"{test_count:10}"
        )

    print("\nLocation:", root.resolve())
    print("Manifest:", manifest_path)

    print(
        "\nDataset generation completed successfully."
    )


# ==================================================
# COMMAND LINE ENTRY POINT
# ==================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Generate diverse annotated "
            "synthetic invoice images."
        )
    )

    parser.add_argument(
        "--count",
        type=int,
        default=200
    )

    parser.add_argument(
        "--output",
        default="dataset_diverse"
    )

    args = parser.parse_args()

    generate(
        args.count,
        Path(args.output)
    )

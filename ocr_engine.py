
import os
import time

import numpy as np
import pytesseract

from preprocessing import generate_variants


if os.name == "nt":
    path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    if os.path.isfile(path):
        pytesseract.pytesseract.tesseract_cmd = path


def extract_words(image, psm=6):

    data = pytesseract.image_to_data(
        image,
        lang="eng",
        config=f"--oem 3 --psm {psm}",
        output_type=pytesseract.Output.DICT
    )

    height, width = image.shape[:2]
    words = []

    for i, text in enumerate(data["text"]):

        text = text.strip()

        if not text:
            continue

        confidence = float(data["conf"][i])

        if confidence < 0:
            continue

        x = int(data["left"][i])
        y = int(data["top"][i])
        w = int(data["width"][i])
        h = int(data["height"][i])

        words.append({
            "text": text,
            "confidence": confidence / 100,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "x_norm": x / width,
            "y_norm": y / height,
            "width_norm": w / width,
            "height_norm": h / height,
            "block": int(data["block_num"][i]),
            "paragraph": int(data["par_num"][i]),
            "line": int(data["line_num"][i])
        })

    return words


def calculate_ocr_score(words):

    if not words:
        return 0.0

    weights = [
        max(1, len(word["text"]))
        for word in words
    ]

    confidence = np.average(
        [word["confidence"] for word in words],
        weights=weights
    )

    character_count = sum(
        len(word["text"]) for word in words
    )

    valid_characters = sum(
        c.isalnum()
        for word in words
        for c in word["text"]
    )

    valid_ratio = (
        valid_characters / max(1, character_count)
    )

    coverage = min(character_count / 150, 1.0)

    score = (
        0.70 * confidence
        + 0.15 * valid_ratio
        + 0.15 * coverage
    )

    return float(score)


def build_segment(words, image_shape):

    height, width = image_shape[:2]

    left = min(w["x"] for w in words)
    top = min(w["y"] for w in words)

    right = max(
        w["x"] + w["width"] for w in words
    )

    bottom = max(
        w["y"] + w["height"] for w in words
    )

    return {
        "text": " ".join(w["text"] for w in words),
        "x": left / width,
        "y": top / height,
        "width": (right - left) / width,
        "height": (bottom - top) / height,
        "confidence": float(np.mean([
            w["confidence"] for w in words
        ])),
        "words": words
    }


def reconstruct_lines(words, image_shape):

    if not words:
        return []

    groups = {}

    for word in words:

        key = (
            word["block"],
            word["paragraph"],
            word["line"]
        )

        groups.setdefault(key, []).append(word)

    segments = []
    image_width = image_shape[1]

    for group in groups.values():

        group.sort(key=lambda w: w["x"])

        median_height = float(np.median([
            w["height"] for w in group
        ]))

        gap_threshold = max(
            median_height * 2.5,
            image_width * 0.035
        )

        current = [group[0]]

        for word in group[1:]:

            previous = current[-1]

            gap = word["x"] - (
                previous["x"] + previous["width"]
            )

            if gap > gap_threshold:

                segments.append(
                    build_segment(current, image_shape)
                )

                current = [word]

            else:
                current.append(word)

        if current:
            segments.append(
                build_segment(current, image_shape)
            )

    segments.sort(
        key=lambda line: (line["y"], line["x"])
    )

    return segments


def run_ocr_v2(image):

    start = time.perf_counter()

    variants, quality = generate_variants(image)

    experiments = []
    best = None

    # Evaluate each preprocessing variant.
    for name, variant in variants.items():

        words = extract_words(variant, psm=6)
        score = calculate_ocr_score(words)

        result = {
            "variant": name,
            "psm": 6,
            "score": score,
            "word_count": len(words),
            "words": words,
            "image": variant
        }

        experiments.append({
            "variant": name,
            "psm": 6,
            "score": round(score, 4),
            "word_count": len(words)
        })

        if best is None or score > best["score"]:
            best = result

    # Test an alternative layout mode only
    # on the best preprocessing variant.
    words = extract_words(best["image"], psm=11)
    score = calculate_ocr_score(words)

    experiments.append({
        "variant": best["variant"],
        "psm": 11,
        "score": round(score, 4),
        "word_count": len(words)
    })

    if score > best["score"]:

        best = {
            "variant": best["variant"],
            "psm": 11,
            "score": score,
            "word_count": len(words),
            "words": words,
            "image": best["image"]
        }

    lines = reconstruct_lines(
        best["words"],
        best["image"].shape
    )

    return {
        "image": best["image"],
        "words": best["words"],
        "lines": lines,
        "text": "\n".join(
            line["text"] for line in lines
        ),
        "selected_variant": best["variant"],
        "selected_psm": best["psm"],
        "ocr_score": round(best["score"], 4),
        "word_count": best["word_count"],
        "line_count": len(lines),
        "runtime_seconds": round(
            time.perf_counter() - start, 3
        ),
        "quality": quality,
        "experiments": experiments
    }


def run_ocr(image):
    import cv2
    start = time.perf_counter()
    result = run_ocr_v2(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = min(1.0, 2400 / max(h, w))
    if scale < 1:
        gray = cv2.resize(gray, (max(1,int(w*scale)), max(1,int(h*scale))), interpolation=cv2.INTER_AREA)
    def rank(words):
        chars = sum(len(w['text']) for w in words)
        return calculate_ocr_score(words) * np.log1p(chars)
    best = rank(result['words'])
    for psm in (11, 6):
        words = extract_words(gray, psm)
        score = rank(words)
        result['experiments'].append(dict(variant='original', psm=psm, score=round(calculate_ocr_score(words),4), word_count=len(words)))
        if score > best:
            best = score
            lines = reconstruct_lines(words, gray.shape)
            result.update(image=gray, words=words, lines=lines, text='\n'.join(l['text'] for l in lines), selected_variant='original', selected_psm=psm, ocr_score=round(calculate_ocr_score(words),4), word_count=len(words), line_count=len(lines))
        if psm == 11 and len(words) >= 40 and calculate_ocr_score(words) >= .85:
            break
    result['runtime_seconds'] = round(time.perf_counter()-start,3)
    return result

from field_extractor import extract_fields, normalize
from collections import defaultdict
import cv2

run_ocr_v3 = run_ocr


def run_ocr(image):

    start = time.perf_counter()
    result = run_ocr_v3(image)

    passes = [{
        "name": "selected",
        "lines": result["lines"],
        "score": result["ocr_score"]
    }]

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    h, w = gray.shape

    # Enlarge small invoices for OCR.
    scale = min(2.5, 1800 / max(h, w))

    if scale > 1:
        gray = cv2.resize(
            gray, None,
            fx=scale, fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

    for psm in (6, 11):

        words = extract_words(gray, psm)

        passes.append({
            "name": f"upscaled_psm_{psm}",
            "lines": reconstruct_lines(
                words, gray.shape
            ),
            "score": calculate_ocr_score(words)
        })

    # Inverted image can recover white text
    # printed inside dark total boxes.
    inverted = cv2.bitwise_not(gray)

    words = extract_words(inverted, 11)

    passes.append({
        "name": "inverted",
        "lines": reconstruct_lines(
            words, inverted.shape
        ),
        "score": calculate_ocr_score(words)
    })

    result["ocr_passes"] = passes

    result["runtime_seconds"] = round(
        time.perf_counter() - start, 3
    )

    return result


def fuse_fields(result):

    votes = defaultdict(
        lambda: defaultdict(float)
    )

    display_values = {}

    for item in result["ocr_passes"]:

        fields = extract_fields(item["lines"])

        for field, value in fields.items():

            if not value:
                continue

            normalized = normalize(value, field)

            if not normalized:
                continue

            votes[field][normalized] += (
                0.5 + item["score"]
            )

            display_values[
                (field, normalized)
            ] = value

    output = {}

    for field in [
        "vendor_name",
        "invoice_number",
        "date",
        "total_amount"
    ]:

        if not votes[field]:
            output[field] = ""
            continue

        winner = max(
            votes[field],
            key=votes[field].get
        )

        output[field] = display_values[
            (field, winner)
        ]

    return output

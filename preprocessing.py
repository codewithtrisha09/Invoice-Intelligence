
import cv2
import numpy as np


def resize_document(image, max_side=1800):
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))

    if scale < 1:
        image = cv2.resize(
            image,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA
        )

    return image


def order_points(points):
    points = np.asarray(points, dtype=np.float32)
    ordered = np.zeros((4, 2), dtype=np.float32)

    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).ravel()

    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]

    return ordered


def perspective_correction(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    edges = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), np.uint8)
    )

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in sorted(
        contours, key=cv2.contourArea, reverse=True
    )[:10]:

        area_ratio = cv2.contourArea(contour) / (h * w)

        if area_ratio < 0.45:
            continue

        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(
            contour, 0.02 * perimeter, True
        )

        if len(polygon) != 4:
            continue

        if not cv2.isContourConvex(polygon):
            continue

        points = order_points(polygon.reshape(4, 2))

        if len(np.unique(points, axis=0)) != 4:
            continue

        tl, tr, br, bl = points

        width = int(max(
            np.linalg.norm(tr - tl),
            np.linalg.norm(br - bl)
        ))

        height = int(max(
            np.linalg.norm(bl - tl),
            np.linalg.norm(br - tr)
        ))

        if min(width, height) < 100:
            continue

        if not 0.3 <= width / height <= 3.0:
            continue

        destination = np.float32([
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ])

        matrix = cv2.getPerspectiveTransform(
            points, destination
        )

        corrected = cv2.warpPerspective(
            image, matrix, (width, height),
            borderValue=(255, 255, 255)
        )

        return corrected, True

    return image.copy(), False


def assess_quality(gray):
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    blur_score = float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )

    small = cv2.resize(gray, (128, 128))

    illumination = cv2.GaussianBlur(
        small, (31, 31), 0
    )

    unevenness = float(
        np.percentile(illumination, 90)
        - np.percentile(illumination, 10)
    )

    return {
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "blur_score": round(blur_score, 2),
        "illumination_variation": round(unevenness, 2),
        "low_contrast": contrast < 35,
        "possible_shadow": unevenness > 30,
        "possible_blur": blur_score < 80
    }


def remove_shadows(gray):
    kernel_size = max(
        31, (min(gray.shape) // 15) | 1
    )

    kernel_size = min(kernel_size, 101)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    background = cv2.morphologyEx(
        gray, cv2.MORPH_CLOSE, kernel
    )

    background = cv2.GaussianBlur(
        background, (21, 21), 0
    )

    corrected = cv2.divide(
        gray,
        np.maximum(background, 1),
        scale=255
    )

    # Blend with original to limit overcorrection.
    return cv2.addWeighted(
        gray, 0.35, corrected, 0.65, 0
    )


def estimate_skew(gray):
    edges = cv2.Canny(gray, 50, 150)

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=60,
        minLineLength=max(40, gray.shape[1] // 10),
        maxLineGap=15
    )

    if lines is None:
        return 0.0

    angles = []

    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        angle = np.degrees(
            np.arctan2(y2 - y1, x2 - x1)
        )

        angle = (angle + 90) % 180 - 90

        if abs(angle) <= 25:
            angles.append(angle)

    if len(angles) < 3:
        return 0.0

    return float(np.median(angles))


def deskew(gray):
    angle = estimate_skew(gray)

    if abs(angle) < 0.3:
        return gray.copy(), 0.0

    h, w = gray.shape

    matrix = cv2.getRotationMatrix2D(
        (w / 2, h / 2), angle, 1.0
    )

    cosine = abs(matrix[0, 0])
    sine = abs(matrix[0, 1])

    new_w = int(np.ceil(h * sine + w * cosine))
    new_h = int(np.ceil(h * cosine + w * sine))

    matrix[0, 2] += new_w / 2 - w / 2
    matrix[1, 2] += new_h / 2 - h / 2

    corrected = cv2.warpAffine(
        gray,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderValue=255
    )

    return corrected, round(angle, 2)


def enhance_contrast(gray):
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(gray)


def generate_variants(image):
    if image is None or image.size == 0:
        raise ValueError("Invalid invoice image")

    image = resize_document(image)

    corrected, perspective_applied = (
        perspective_correction(image)
    )

    gray = cv2.cvtColor(
        corrected, cv2.COLOR_BGR2GRAY
    )

    gray, skew_angle = deskew(gray)

    quality = assess_quality(gray)

    variants = {
        "grayscale": gray
    }

    enhanced = gray.copy()

    if quality["possible_shadow"]:
        enhanced = remove_shadows(enhanced)

    if quality["low_contrast"]:
        enhanced = enhance_contrast(enhanced)

    enhanced = cv2.fastNlMeansDenoising(
        enhanced, None, 7, 7, 21
    )

    variants["adaptive"] = enhanced

    variants["contrast"] = enhance_contrast(gray)

    metadata = {
        **quality,
        "perspective_corrected": perspective_applied,
        "skew_angle": skew_angle,
        "variants_generated": len(variants)
    }

    return variants, metadata


def preprocess(image):
    variants, _ = generate_variants(image)
    return variants["adaptive"]

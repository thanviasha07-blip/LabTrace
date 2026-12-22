import cv2
import re


def normalize_number(text):

    text = re.sub(r"\.{2,}", ".", text)

    if text.startswith(".") and text.count(".") > 1:
        text = text.lstrip(".")

    if text.count(".") > 1:
        return None

    try:
        return float(text)
    except ValueError:
        return None


def merge_digits(digits, H):

    digits = sorted(digits, key=lambda b: b[0])
    merged = []

    for x, y, w, h in digits:

        if not merged:
            merged.append((x, y, w, h))
            continue

        px, py, pw, ph = merged[-1]

        gap = x - (px + pw)

        overlap_y = max(
            0,
            min(y+h, py+ph) - max(y, py)
        )

        combined_width = (
            max(px+pw, x+w) - min(px, x)
        )

        if (
            gap <= H * 0.025
            and overlap_y >= min(h, ph)*0.5
            and combined_width <= H * 0.65
        ):
            nx = min(px, x)
            ny = min(py, y)
            nx2 = max(px+pw, x+w)
            ny2 = max(py+ph, y+h)

            merged[-1] = (
                nx, ny, nx2-nx, ny2-ny
            )

        else:
            merged.append((x, y, w, h))

    return merged


def segment_characters(gray, repair=True):

    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    if repair:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (3, 3)
        )

        binary = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE, kernel
        )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    H = gray.shape[0]

    digits = []
    dots = []

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        if h >= H * 0.35 and w >= 5:
            digits.append((x, y, w, h))

        elif (
            h >= 3 and w >= 3
            and h <= H * 0.20
            and y + h/2 >= H * 0.65
        ):
            dots.append((x, y, w, h))

    if repair:
        digits = merge_digits(digits, H)

    characters = [
        (box, "digit") for box in digits
    ]

    for x, y, w, h in dots:

        cx = x + w/2
        cy = y + h/2

        inside_digit = any(
            dx <= cx <= dx+dw
            and dy <= cy <= dy+dh
            for dx, dy, dw, dh in digits
        )

        if not inside_digit:
            characters.append(
                ((x, y, w, h), "dot")
            )

    characters.sort(
        key=lambda item: item[0][0]
    )

    return characters


def recognize_number(gray, reader, repair=True):

    if gray is None or gray.size == 0:
        return {
            "raw_text": "",
            "value": None,
            "characters": []
        }

    if gray.ndim == 3:
        gray = cv2.cvtColor(
            gray, cv2.COLOR_BGR2GRAY
        )

    characters = segment_characters(
        gray, repair=repair
    )

    text = ""
    details = []

    for (x, y, w, h), kind in characters:

        if kind == "dot":
            text += "."

            details.append({
                "text": ".",
                "confidence": None,
                "bbox": [x, y, w, h]
            })

            continue

        crop = gray[y:y+h, x:x+w]

        padded = cv2.copyMakeBorder(
            crop,
            15, 15, 15, 15,
            cv2.BORDER_CONSTANT,
            value=255
        )

        result = reader.recognize(
            padded,
            allowlist="0123456789",
            detail=1
        )

        digit = result[0][1] if result else "?"

        confidence = (
            float(result[0][2]) if result else 0
        )

        if len(digit) != 1:
            digit = "?"

        text += digit

        details.append({
            "text": digit,
            "confidence": confidence,
            "bbox": [x, y, w, h]
        })

    return {
        "raw_text": text,
        "value": normalize_number(text),
        "characters": details
    }

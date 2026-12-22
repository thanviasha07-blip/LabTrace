import cv2
import re
import numpy as np

from src.table_detection import detect_table
from src.numeric_ocr import recognize_number


def clean_table_image(image):

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    ) if image.ndim == 3 else image.copy()

    H, W = gray.shape

    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21, 10
    )

    horizontal = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        np.ones((1, max(15, W//3)), np.uint8)
    )

    vertical = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        np.ones((max(15, H//10), 1), np.uint8)
    )

    mask = cv2.bitwise_or(horizontal, vertical)

    mask = cv2.dilate(
        mask,
        np.ones((3, 3), np.uint8)
    )

    return cv2.inpaint(
        gray, mask, 3, cv2.INPAINT_TELEA
    )


def extract_cell(gray, bbox):

    x1, y1, x2, y2 = bbox

    margin_x = max(2, int((x2-x1)*0.04))
    margin_y = max(2, int((y2-y1)*0.04))

    crop = gray[
        y1+margin_y:y2-margin_y,
        x1+margin_x:x2-margin_x
    ]

    if crop.size == 0:
        return None

    return cv2.resize(
        crop, None,
        fx=3, fy=3,
        interpolation=cv2.INTER_CUBIC
    )


def recognize_text(crop, reader):

    if crop is None:
        return ""

    result = reader.recognize(
        crop,
        detail=0
    )

    return " ".join(result).strip()


def extract_grid_table(image, reader):

    grid = detect_table(image)

    if grid is None:
        return None

    if not (
        2 <= grid["columns"] <= 15
        and 2 <= grid["rows"] <= 40
    ):
        return None

    cleaned = clean_table_image(image)

    columns = []
    rows = []

    for r, cells in enumerate(grid["cells"]):

        row = []

        for cell in cells:

            crop = extract_cell(
                cleaned, cell["bbox"]
            )

            if crop is None:
                if r == 0:
                    columns.append("")
                else:
                    row.append(None)
                continue

            text = recognize_text(crop, reader)

            if r == 0:
                columns.append(text)
                continue

            # Accept valid whole-cell numbers first.
            if re.fullmatch(
                r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)",
                text
            ):
                row.append(float(text))
                continue

            # Preserve mixed-content cells.
            if re.search(r"[A-Za-z]", text):
                row.append(text)
                continue

            numeric = recognize_number(
                crop, reader, repair=True
            )

            value = numeric["value"]

            if value is not None:
                row.append(value)
            else:
                row.append(text or None)

        if r > 0:
            rows.append(row)

    if not any(columns) or not rows:
        return None

    return {
        "title": None,
        "columns": columns,
        "rows": rows
    }

import cv2
import numpy as np


def find_peaks(profile, threshold):

    indices = np.where(profile >= threshold)[0]

    if len(indices) == 0:
        return []

    groups = np.split(
        indices,
        np.where(np.diff(indices) > 1)[0] + 1
    )

    return [
        int(group[np.argmax(profile[group])])
        for group in groups
    ]


def detect_table(image):

    if image is None or image.size == 0:
        return None

    if image.ndim == 3:
        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )
    else:
        gray = image

    H, W = gray.shape

    ink = (gray < 140).astype(np.uint8)

    horizontal_band = cv2.dilate(
        ink, np.ones((7, 1), np.uint8)
    )

    horizontal_profile = horizontal_band.sum(axis=1)

    ys = find_peaks(
        horizontal_profile, W * 0.40
    )

    groups = []

    for y in ys:

        if not groups or y-groups[-1][-1] > H*0.08:
            groups.append([y])
        else:
            groups[-1].append(y)

    candidates = [
        group for group in groups
        if len(group) >= 3
    ]

    if not candidates:
        return None

    ys = max(candidates, key=len)

    top, bottom = ys[0], ys[-1]

    roi = ink[top:bottom+1, :]

    vertical_band = cv2.dilate(
        roi, np.ones((1, 7), np.uint8)
    )

    vertical_profile = vertical_band.sum(axis=0)

    xs = find_peaks(
        vertical_profile, roi.shape[0]*0.50
    )

    if len(xs) < 2:
        return None

    cells = []

    for r in range(len(ys)-1):

        row = []

        for c in range(len(xs)-1):

            row.append({
                "row": r,
                "column": c,
                "bbox": [
                    xs[c], ys[r],
                    xs[c+1], ys[r+1]
                ]
            })

        cells.append(row)

    return {
        "x_edges": xs,
        "y_edges": ys,
        "rows": len(ys)-1,
        "columns": len(xs)-1,
        "cells": cells
    }

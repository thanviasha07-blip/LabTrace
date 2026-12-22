import re
from copy import deepcopy
from difflib import SequenceMatcher


VOCABULARY = [
    "experiment", "physics", "chemistry",
    "aim", "objective", "apparatus", "equipment",
    "method", "procedure", "observation",
    "observations", "results", "result",
    "conclusion", "calculations", "precautions",
    "errors", "measurement", "length", "width",
    "height", "diameter", "radius", "curvature",
    "pendulum", "period", "frequency", "swings",
    "stopwatch", "seconds", "mass", "weight",
    "energy", "velocity", "acceleration",
    "distance", "time", "average", "mean",
    "reading", "voltage", "current", "resistance",
    "convex", "concave", "lens", "focal",
    "spherometer", "temperature", "pressure",
    "the", "then", "with", "from", "repeat",
    "measure", "divide", "longer", "shorter"
]


def correct_word(word):
    normalized = word.lower()

    if normalized in VOCABULARY:
        return word

    # Avoid modifying numerical values and short words.
    if len(word) < 4 or not word.isalpha():
        return word

    candidates = sorted(
        [
            (
                SequenceMatcher(
                    None, normalized, candidate
                ).ratio(),
                candidate
            )
            for candidate in VOCABULARY
        ],
        reverse=True
    )

    best_score, best_word = candidates[0]
    second_score = candidates[1][0]

    # Only accept relatively unambiguous matches.
    if best_score >= 0.80 and best_score - second_score >= 0.08:
        return best_word

    return word


def correct_text(text):
    return re.sub(
        r"[A-Za-z]+",
        lambda match: correct_word(match.group()),
        text
    )


def refine_ocr(ocr_data):
    refined = deepcopy(ocr_data)
    corrections = []

    for block in refined["blocks"]:
        original = block["text"]
        corrected = correct_text(original)

        if original != corrected:
            corrections.append({
                "block_id": block["block_id"],
                "original": original,
                "corrected": corrected
            })

        block["text"] = corrected

    # Reconstruct text while preserving reading order.
    rows = {}

    for block in refined["blocks"]:
        rows.setdefault(
            block["row_index"], []
        ).append(block["text"])

    refined["full_text"] = "\n".join(
        " ".join(rows[index])
        for index in sorted(rows)
    )

    refined["postprocessing"] = {
        "correction_count": len(corrections),
        "corrections": corrections
    }

    return refined
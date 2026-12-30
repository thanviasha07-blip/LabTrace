import json
import re
import math


def normalize(value):
    if isinstance(value, str):
        value = value.strip().lower()
        value = re.sub(r"\s+", " ", value)

    return value


def compare_values(expected, predicted):

    if expected is None:
        return 0, 0

    if isinstance(expected, dict):
        if not isinstance(predicted, dict):
            predicted = {}

        correct = 0
        total = 0

        for key, value in expected.items():
            c, t = compare_values(
                value, predicted.get(key)
            )
            correct += c
            total += t

        return correct, total

    if isinstance(expected, list):
        if not isinstance(predicted, list):
            predicted = []

        correct = 0
        total = 0

        for i, value in enumerate(expected):
            actual = predicted[i] if i < len(predicted) else None

            c, t = compare_values(value, actual)
            correct += c
            total += t

        total += max(0, len(predicted) - len(expected))

        return correct, total

    if isinstance(expected, (int, float)):
        if isinstance(predicted, (int, float)):
            match = math.isclose(
                expected, predicted,
                rel_tol=0,
                abs_tol=0.000001
            )
            return int(match), 1

        return 0, 1

    return int(
        normalize(expected) == normalize(predicted)
    ), 1


def evaluate(predicted, expected):

    correct, total = compare_values(
        expected, predicted
    )

    accuracy = (correct / total * 100) if total else 0

    return {
        "correct": correct,
        "total": total,
        "incorrect": total - correct,
        "accuracy": round(accuracy, 2)
    }


def evaluate_files(predicted_path, expected_path):

    with open(predicted_path) as f:
        predicted = json.load(f)

    with open(expected_path) as f:
        expected = json.load(f)

    return evaluate(predicted, expected)

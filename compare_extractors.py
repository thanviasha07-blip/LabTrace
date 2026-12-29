"""Compare old/new LabTrace extractors using existing PaddleOCR JSON only.

Run from the project root after copying extract_v2.py to src/extract.py
and saving the previous source as src/extract_before_v2.py.
No OCR model is initialized and no reference values are used for prediction.
"""
import json
from pathlib import Path
import cv2

from src import extract_before_v2 as old
from src import extract as new
from src.evaluate import evaluate


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def convert_cached_ocr(path, image_path):
    """Build a common LabTrace-shaped input from cached Paddle detections."""
    data = read_json(path)
    if "res" in data:
        data = data["res"]
    if "blocks" in data and "full_text" in data:
        return data

    texts = data["rec_texts"]
    scores = data.get("rec_scores")
    polygons = data.get("rec_polys")
    if polygons is None or len(polygons) != len(texts):
        boxes = data.get("rec_boxes", [])
        polygons = [
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            for x1, y1, x2, y2 in boxes
        ]
    if len(texts) != len(polygons):
        raise ValueError("Recognition text/box counts do not match")

    blocks = [
        {
            "text": text,
            "bbox": box,
            "confidence": float(scores[i]) if scores is not None and i < len(scores) else None,
        }
        for i, (text, box) in enumerate(zip(texts, polygons))
        if str(text).strip()
    ]
    # Both extractors see exactly the same geometry and row indices.
    rows = new.group_ocr_rows(blocks)
    flat = []
    for i, row in enumerate(rows):
        for block in row:
            flat.append(dict(block, row_index=i, reading_order=len(flat)))

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image dimensions: {image_path}")
    return {
        "full_text": "\n".join(" ".join(b["text"] for b in row) for row in rows),
        "blocks": flat,
        "engine_name": "paddleocr",
        "image_size": list(image.shape[:2]),
        "coordinate_space": "original",
        "avg_confidence": (
            sum(float(score) for score in scores) / len(scores)
            if scores is not None and len(scores) else None
        ),
    }


def main():
    cache = Path("outputs/paddle_baseline")
    labels = sorted(Path("dataset/ground_truth").glob("sample*.json"))
    output = Path("outputs/extraction_comparison")
    output.mkdir(parents=True, exist_ok=True)
    if not labels:
        raise SystemExit("No ground-truth JSON files found.")

    totals = {"old": {"correct": 0, "total": 0}, "new": {"correct": 0, "total": 0}}
    failures = []
    report = {}
    for label in labels:
        name = label.stem
        try:
            candidates = sorted(Path("dataset/raw").glob(f"{name}.*"))
            if len(candidates) != 1:
                raise ValueError(f"Expected one raw image, found {len(candidates)}")
            data = convert_cached_ocr(cache / f"{name}.json", candidates[0])
            before = old.extract_from_ocr(data)
            after = new.extract_from_ocr(data)
            expected = read_json(label)
            bscore = evaluate(before, expected)
            ascore = evaluate(after, expected)

            # Save all recognized text/geometry alongside the new prediction.
            with (output / f"{name}_old.json").open("w", encoding="utf-8") as f:
                json.dump(before, f, ensure_ascii=False, indent=2)
            with (output / f"{name}_new.json").open("w", encoding="utf-8") as f:
                json.dump(new.extract_from_ocr(data, include_ocr=True), f, ensure_ascii=False, indent=2)

            for mode, score in (("old", bscore), ("new", ascore)):
                totals[mode]["correct"] += score["correct"]
                totals[mode]["total"] += score["total"]
            report[name] = {"old": bscore, "new": ascore,
                            "old_tables": len(before["tables"]), "new_tables": len(after["tables"])}
            print(f"{name}: {bscore['accuracy']:6.2f}% -> {ascore['accuracy']:6.2f}%"
                  f" | tables {len(before['tables'])} -> {len(after['tables'])}")
        except Exception as exc:
            failures.append({"sample": name, "error": str(exc)})
            print(f"{name}: FAILED: {exc}")

    for mode in totals:
        c = totals[mode]["correct"]
        t = totals[mode]["total"]
        totals[mode]["accuracy"] = round(100 * c / t, 2) if t else 0.0

    summary = {"samples_evaluated": len(report), "samples_expected": len(labels),
               "totals": totals, "failures": failures, "samples": report}
    (output / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nEvaluated: {len(report)}/{len(labels)}")
    for mode, score in totals.items():
        print(f"{mode}: {score['correct']}/{score['total']} ({score['accuracy']:.2f}%)")
    print(f"Report: {output / 'report.json'}")
    if failures:
        print("Incomplete comparison: failed samples are listed and excluded from these paired totals.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

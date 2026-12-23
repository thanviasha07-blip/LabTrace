import argparse
import json
from pathlib import Path

from src.pipeline import process_image, save_record
from src.evaluate import evaluate


RAW_DIR = Path("dataset/raw")
GT_DIR = Path("dataset/ground_truth")
OUTPUT_DIR = Path("outputs/benchmark")

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".webp", ".tiff"}


def run_benchmark(engine='easyocr'):

    results = []
    failures = []

    totals = {
        "raw": {"correct": 0, "total": 0},
        "processed": {"correct": 0, "total": 0}
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted(
        path for path in RAW_DIR.iterdir()
        if path.suffix.lower() in SUPPORTED
    )

    for image in images:

        gt_path = GT_DIR / f"{image.stem}.json"

        if not gt_path.exists():
            failures.append({
                "sample": image.name,
                "error": "Missing ground truth"
            })
            continue

        print(f"\nProcessing {image.name}")

        try:
            with open(gt_path, encoding="utf-8") as f:
                expected = json.load(f)

            sample_result = {"sample": image.name}

            for mode in ["raw", "processed"]:

                predicted = process_image(
                    image,
                    preprocess=(mode == "processed"),
                    engine=engine
                )

                save_record(
                    predicted,
                    OUTPUT_DIR / f"{image.stem}_{mode}.json"
                )

                scores = evaluate(predicted, expected)
                sample_result[mode] = scores

            for mode in ["raw", "processed"]:
                scores = sample_result[mode]

                totals[mode]["correct"] += scores["correct"]
                totals[mode]["total"] += scores["total"]

                print(f"{mode}: {scores['accuracy']}%")

            sample_result["improvement"] = round(
                sample_result["processed"]["accuracy"]
                - sample_result["raw"]["accuracy"],
                2
            )

            results.append(sample_result)

        except Exception as error:
            print(f"Failed: {error}")
            failures.append({
                "sample": image.name,
                "error": str(error)
            })

    summary = {}

    for mode, values in totals.items():

        correct = values["correct"]
        total = values["total"]

        summary[mode] = {
            "correct": correct,
            "total": total,
            "incorrect": total - correct,
            "accuracy": round(
                correct / total * 100, 2
            ) if total else None
        }

    report = {
        "engine": engine,
        "samples_found": len(images),
        "samples_evaluated": len(results),
        "samples_failed": len(failures),
        "summary": summary,
        "results": results,
        "failures": failures
    }

    report_path = OUTPUT_DIR / "report.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\n===== BENCHMARK SUMMARY =====")
    print(f"Samples evaluated: {len(results)}/{len(images)}")
    print(json.dumps(summary, indent=4))
    print(f"Report saved to: {report_path}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--engine",
        choices=["easyocr", "trocr", "paddleocr"],
        default="easyocr"
    )
    args = parser.parse_args()
    report = run_benchmark(engine=args.engine)
    raise SystemExit(
        1 if report["samples_failed"]
        or not report["samples_evaluated"] else 0
    )

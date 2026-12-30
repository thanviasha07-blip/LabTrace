import argparse
import json
from pathlib import Path

import cv2

from src.ocr import run_ocr, run_ocr_on_image_path
from src.extract import extract_from_ocr
from src.evaluate import evaluate_files
from src.verification import verify_record


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


def validate_input(image_path):
    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    if path.stat().st_size == 0:
        raise ValueError("Input file is empty")

    image = cv2.imread(str(path))

    if image is None:
        raise ValueError("Image is corrupt or unreadable")

    return image


def process_image(
    image_path,
    preprocess=True,
    table_mode="spatial",
    engine="easyocr",
    include_ocr=False,
    include_verification=False,
    compare_modes=False,
    row_key_headers=(),
):
    image = validate_input(image_path)

    if preprocess:
        ocr_result = run_ocr_on_image_path(str(image_path), engine=engine)
    else:
        ocr_result = run_ocr(
            image,
            engine=engine,
            source_path=str(image_path),
            coordinate_space="original"
        )

    ocr_dict = ocr_result.to_dict()
    record = extract_from_ocr(ocr_dict)

    if table_mode == "grid":
        import easyocr
        from src.table_extraction import extract_grid_table

        reader = easyocr.Reader(["en"], gpu=False)
        table = extract_grid_table(image, reader)

        if table is not None:
            record["tables"] = [table]

    if include_ocr:
        record["ocr"] = {
            "engine": ocr_result.engine_name,
            "avg_confidence": ocr_result.avg_confidence,
            "full_text": ocr_result.full_text,
            "coordinate_space": ocr_result.coordinate_space,
            "image_size": list(ocr_result.image_size),
            "blocks": [b.to_dict() for b in ocr_result.blocks],
        }

    if include_verification:
        alt_record = None
        alt_ocr_dict = None
        primary_name = "processed" if preprocess else "raw"
        alternate_name = "raw" if preprocess else "processed"

        if compare_modes:
            if preprocess:
                alt_ocr_result = run_ocr(
                    image,
                    engine=engine,
                    source_path=str(image_path),
                    coordinate_space="original",
                )
            else:
                alt_ocr_result = run_ocr_on_image_path(str(image_path), engine=engine)
            alt_ocr_dict = alt_ocr_result.to_dict()
            alt_record = extract_from_ocr(alt_ocr_dict)

        record["verification"] = verify_record(
            record,
            ocr_result=ocr_dict,
            alternate_record=alt_record,
            alternate_ocr_result=alt_ocr_dict,
            image=image,
            primary_name=primary_name,
            alternate_name=alternate_name,
            row_key_headers=row_key_headers,
        )

    return record


def save_record(record, output_path):
    path = Path(output_path)

    if path.suffix.lower() != ".json":
        raise ValueError("Output must be a JSON file")

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=4, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(
        description="LabTrace handwritten lab record extraction and verification"
    )

    parser.add_argument("image")
    parser.add_argument("--raw", action="store_true")
    parser.add_argument(
        "--engine",
        choices=["easyocr", "trocr", "paddleocr"],
        default="easyocr"
    )
    parser.add_argument("--output")
    parser.add_argument(
        "--table-mode",
        choices=["spatial", "grid"],
        default="spatial"
    )
    parser.add_argument("--ground-truth")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run independent validation, evidence tracking, and confidence scoring"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also run the alternate raw/preprocessed pass to detect conflicts"
    )

    args = parser.parse_args()

    mode = "raw" if args.raw else "processed"

    output_path = args.output or (
        f"outputs/{Path(args.image).stem}_{mode}.json"
    )

    try:
        if Path(output_path).resolve() == Path(args.image).resolve():
            raise ValueError("Output cannot overwrite input image")

        record = process_image(
            args.image,
            preprocess=not args.raw,
            table_mode=args.table_mode,
            engine=args.engine,
            include_ocr=args.verify,
            include_verification=args.verify or args.compare,
            compare_modes=args.compare,
        )

        save_record(record, output_path)

        print(f"Processing mode: {mode}")
        print(f"Tables detected: {len(record['tables'])}")
        print(f"Output saved to: {output_path}")

        if "verification" in record:
            summary = record["verification"]["summary"]
            print("\nVerification Summary:")
            print(json.dumps(summary, indent=4))

        if args.ground_truth:
            scores = evaluate_files(
                output_path,
                args.ground_truth
            )

            print("\nEvaluation:")
            print(json.dumps(scores, indent=4))

        return 0

    except Exception as error:
        print(f"Error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

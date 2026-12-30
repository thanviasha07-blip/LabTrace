"""Compare cached extraction JSON pairs without re-running OCR."""
import argparse
import json
from collections import Counter
from pathlib import Path

from src.conflicts import detect_conflicts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left-dir", type=Path, default=Path("outputs/benchmark"))
    parser.add_argument("--right-dir", type=Path, default=Path("outputs/benchmark"))
    parser.add_argument("--left-suffix", default="_raw")
    parser.add_argument("--right-suffix", default="_processed")
    parser.add_argument("--left-name", default="raw")
    parser.add_argument("--right-name", default="processed")
    parser.add_argument("--output", type=Path, default=Path("outputs/conflict_report.json"))
    args = parser.parse_args()

    def candidates(directory, suffix):
        return {p.stem[:-len(suffix)] if suffix else p.stem: p
                for p in sorted(directory.glob(f"*{suffix}.json"))
                if p.is_file() and p.stem.endswith(suffix)}

    left = candidates(args.left_dir, args.left_suffix)
    right = candidates(args.right_dir, args.right_suffix)
    shared = sorted(set(left) & set(right))
    if not shared:
        print("No matched extraction pairs found.")
        print(f"Left:  {args.left_dir}/*{args.left_suffix}.json ({len(left)})")
        print(f"Right: {args.right_dir}/*{args.right_suffix}.json ({len(right)})")
        return 1

    results = {}
    failures = {}
    counts = Counter()
    totals = Counter()
    for name in shared:
        a, b = left[name], right[name]
        if a.resolve() == b.resolve():
            failures[name] = "Identical file path on both sides; no independent comparison."
            continue
        try:
            first = json.loads(a.read_text(encoding="utf-8"))
            second = json.loads(b.read_text(encoding="utf-8"))
            report = detect_conflicts(first, second, left_name=args.left_name, right_name=args.right_name)
            report["input_files"] = [str(a), str(b)]
            results[name] = report
            counts[report["status"]] += 1
            s = report["summary"]
            for k in ("conflict_count", "alignment_issue_count", "compared_fields", "matched_tables",
                      "matched_rows", "matched_cells"):
                totals[k] += s[k]
            print(f"{name:12} | {report['status']:17} | "
                  f"conflicts: {s['conflict_count']:3} | alignment gaps: {s['alignment_issue_count']:2} | "
                  f"matched cells: {s['matched_cells']:3}")
        except (ValueError, OSError, TypeError) as exc:
            failures[name] = str(exc)
            print(f"{name}: FAILED: {exc}")

    final = {
        "paired_samples": len(shared),
        "evaluated_samples": len(results),
        "status_counts": dict(counts),
        "totals": dict(totals),
        "missing_left": sorted(set(right)-set(left)),
        "missing_right": sorted(set(left)-set(right)),
        "failures": failures,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.resolve() in {p.resolve() for p in [*left.values(), *right.values()]}:
        parser.error("Output path cannot overwrite a comparison input.")
    args.output.write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSTATUS SUMMARY:", dict(counts))
    print("TOTALS:", dict(totals))
    print(f"Report saved: {args.output}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())

"""Upgraded Streamlit verification dashboard for LabTrace.

Displays:
- Field-level confidence scores, flags, and scoring formula
- Scientific & structural validation status
- Failed mathematical rules with expected vs. observed vs. tolerance explanations
- Cross-attempt conflicts (raw vs. preprocessed / alternate records)
- Source evidence with OCR bounding-box overlays and original text snippets
- Dataset & benchmark summary across all 30+ unique labelled samples

Run with:
    streamlit run dashboard.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.evaluate import evaluate as evaluate_fields
from src.pipeline import process_image
from src.verification import verify_record

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "dataset" / "raw"
GT_DIR = ROOT / "dataset" / "ground_truth"
CONFLICTS_DIR = ROOT / "dataset" / "conflicts"
FINAL_BENCHMARK = ROOT / "reports" / "final_verification_benchmark.json"
CONFLICT_REPORT = ROOT / "reports" / "conflict_report.json"

STATUS_BADGE = {
    "VERIFIED": ("#15803d", "VERIFIED"),
    "PASS": ("#15803d", "PASS"),
    "WARNING": ("#b45309", "WARNING"),
    "FAIL": ("#b91c1c", "FAIL"),
    "CONFLICTS_FOUND": ("#b91c1c", "CONFLICTS FOUND"),
    "AGREEMENT": ("#15803d", "AGREEMENT"),
    "INCONCLUSIVE": ("#b45309", "INCONCLUSIVE"),
    "NOT_APPLICABLE": ("#475569", "N/A"),
    "NOT_COMPARED": ("#475569", "NOT COMPARED"),
}


st.set_page_config(
    page_title="LabTrace — Verifiable Lab Extraction",
    page_icon="🧪",
    layout="wide",
)


def _badge(label: str) -> str:
    color, text = STATUS_BADGE.get(label, ("#334155", label))
    return (
        f"<span style='background:{color};color:white;padding:3px 10px;"
        f"border-radius:12px;font-weight:600;font-size:0.85rem'>{text}</span>"
    )


def _draw_evidence_overlay(
    image_bytes: bytes,
    evidence_map: Dict[str, Any],
    flagged_paths: set[str],
) -> Optional[np.ndarray]:
    """Draw OCR bounding boxes onto the image (green=matched, red=flagged)."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None

    h_img, w_img = img.shape[:2]
    src_size = evidence_map.get("image_size")
    scale_x = 1.0
    scale_y = 1.0
    if isinstance(src_size, (list, tuple)) and len(src_size) == 2 and src_size[0] and src_size[1]:
        scale_y = h_img / float(src_size[0])
        scale_x = w_img / float(src_size[1])

    for path, entry in (evidence_map.get("fields") or {}).items():
        bbox = entry.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        pts = np.array(
            [[int(round(x * scale_x)), int(round(y * scale_y))] for x, y in bbox],
            dtype=np.int32,
        )
        color = (0, 0, 220) if path in flagged_paths else (34, 139, 34)
        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _render_verification_report(
    record: Dict[str, Any],
    verification: Dict[str, Any],
    image_bytes: Optional[bytes] = None,
    expected: Optional[Dict[str, Any]] = None,
) -> None:
    summary = verification["summary"]
    validation = verification["validation"]
    conflicts = verification.get("conflicts")
    confidence = verification["confidence"]
    evidence = verification["evidence"]

    st.markdown(
        f"### Verification Status: {_badge(summary['verification_status'])}",
        unsafe_allow_html=True,
    )

    if verification.get("review_reasons"):
        for reason in verification["review_reasons"]:
            st.warning(reason)
    else:
        st.success("All evaluated scientific rules passed with high confidence and no conflicts.")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Validation", summary["validation_status"])
    k2.metric("Failed Rules", summary["failed_rule_count"])
    k3.metric("Conflicts", summary["conflict_count"])
    k4.metric("Avg Confidence", f"{summary['average_confidence']:.1%}")
    img_q = summary.get("image_quality_score")
    k5.metric("Image Quality", f"{img_q:.2f}" if isinstance(img_q, (int, float)) else "N/A")

    if expected is not None:
        clean_pred = {k: v for k, v in record.items() if k not in ("ocr", "verification")}
        scores = evaluate_fields(clean_pred, expected)
        st.caption(
            f"Ground-truth accuracy check: **{scores['accuracy']}%** "
            f"({scores['correct']}/{scores['total']} values matched)"
        )

    tab_val, tab_conf, tab_conflict, tab_ev, tab_data = st.tabs(
        [
            "Validation & Failed Rules",
            "Field Confidence",
            "Conflicts",
            "Source Evidence",
            "Extracted Data & JSON",
        ]
    )

    # 1. Validation & Failed Rules
    with tab_val:
        st.markdown(
            f"**Structural:** {_badge(validation['structural_status'])} &nbsp; "
            f"**Scientific:** {_badge(validation['scientific_status'])}",
            unsafe_allow_html=True,
        )
        failed = [c for c in validation["checks"] if c["status"] == "FAIL"]
        if failed:
            st.error(f"{len(failed)} failed rule(s) detected")
            for chk in failed:
                with st.expander(f"❌ {chk['rule_id']} — {chk['message']}", expanded=True):
                    c_a, c_b, c_c = st.columns(3)
                    c_a.write(f"**Expected:** {chk.get('expected', 'N/A')}")
                    c_b.write(f"**Observed:** {chk.get('observed', 'N/A')}")
                    c_c.write(f"**Allowed Error:** {chk.get('tolerance', 'N/A')}")
                    st.write(f"**Field Paths:** `{chk.get('field_paths', [])}`")
                    if chk.get("evidence"):
                        st.json(chk["evidence"])
        else:
            st.info("No failed rules.")

        all_checks_rows = [
            {
                "Rule ID": c["rule_id"],
                "Status": c["status"],
                "Message": c["message"],
                "Expected": c.get("expected"),
                "Observed": c.get("observed"),
                "Abs Error": c.get("absolute_error"),
                "Tolerance": c.get("tolerance"),
                "Field Paths": ", ".join(c.get("field_paths", [])),
            }
            for c in validation["checks"]
        ]
        st.dataframe(pd.DataFrame(all_checks_rows), use_container_width=True, hide_index=True)

    # 2. Field-level Confidence
    with tab_conf:
        with st.expander("Confidence Scoring Formula"):
            st.code(confidence["formula"], language="text")
            st.json({"weights": confidence["weights"], "thresholds": confidence["thresholds"]})
            st.caption(confidence["note"])

        only_flagged = st.checkbox("Show only flagged / review fields", value=False)
        conf_rows = []
        for path, entry in confidence["fields"].items():
            if only_flagged and not entry["needs_review"]:
                continue
            conf_rows.append(
                {
                    "Field Path": path,
                    "Value": str(entry["value"]),
                    "Score": entry["score"],
                    "Level": entry["level"],
                    "Review?": entry["needs_review"],
                    "OCR": entry["components"]["ocr"],
                    "Agreement": entry["components"]["agreement"],
                    "Format": entry["components"]["format"],
                    "Img Quality": entry["components"]["image_quality"],
                    "Flags": ", ".join(entry["flags"]),
                }
            )
        st.dataframe(pd.DataFrame(conf_rows), use_container_width=True, hide_index=True)

    # 3. Conflicts
    with tab_conflict:
        if conflicts is None:
            st.info("Single-attempt verification — enable cross-attempt comparison or select a conflict demo pair.")
        else:
            st.markdown(
                f"**Conflict Status:** {_badge(conflicts['status'])} &nbsp; "
                f"(conflicts: `{conflicts['summary']['conflict_count']}`, "
                f"alignment issues: `{conflicts['summary']['alignment_issue_count']}`)",
                unsafe_allow_html=True,
            )
            if conflicts["conflicts"]:
                rows = []
                for item in conflicts["conflicts"]:
                    obs = item.get("observations", [{}, {}])
                    rows.append(
                        {
                            "ID": item["conflict_id"],
                            "Type": item["type"],
                            "Attempt 1": f"{obs[0].get('attempt')}: {obs[0].get('value')}",
                            "Attempt 2": f"{obs[1].get('attempt')}: {obs[1].get('value')}",
                            "Field Path": obs[0].get("field_path"),
                            "Reason": item["reason"],
                        }
                    )
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.success("No disagreements found across compared fields.")

            if conflicts.get("alignment_issues"):
                st.subheader("Alignment Issues")
                st.json(conflicts["alignment_issues"])

    # 4. Source Evidence
    with tab_ev:
        flagged = set(confidence.get("flagged_fields", []))
        if image_bytes is not None and evidence.get("ocr_available"):
            overlay = _draw_evidence_overlay(image_bytes, evidence, flagged)
            if overlay is not None:
                st.image(overlay, caption="OCR evidence overlay (green = OK, red = flagged for review)")

        if evidence.get("ocr_available"):
            ev_rows = []
            for path, entry in evidence["fields"].items():
                if entry["match_type"] == "missing":
                    continue
                ev_rows.append(
                    {
                        "Field Path": path,
                        "Extracted Value": str(entry["value"]),
                        "Source Text": entry.get("source_text"),
                        "Match Type": entry["match_type"],
                        "OCR Conf": entry.get("ocr_confidence"),
                        "Ambiguous": entry["ambiguous"],
                        "BBox": str(entry.get("bbox")),
                        "Coord Space": entry.get("coordinate_space"),
                    }
                )
            st.dataframe(pd.DataFrame(ev_rows), use_container_width=True, hide_index=True)
        else:
            st.info(
                "No OCR block bounding boxes attached for this view. Run live OCR mode "
                "or upload an OCRResult JSON to display bounding-box evidence."
            )

    # 5. Extracted Data & JSON
    with tab_data:
        for ti, table in enumerate(record.get("tables", []), 1):
            st.markdown(f"**{table.get('title') or f'Table {ti}'}**")
            cols = table.get("columns", [])
            rows = table.get("rows", [])
            if cols and rows:
                width = max([len(cols)] + [len(r) for r in rows if isinstance(r, list)])
                padded_cols = cols + [f"col_{i+1}" for i in range(len(cols), width)]
                padded_rows = [
                    r + [None] * (width - len(r)) for r in rows if isinstance(r, list)
                ]
                st.dataframe(pd.DataFrame(padded_rows, columns=padded_cols), hide_index=True)
        st.download_button(
            "Download Verification Report (JSON)",
            data=json.dumps(verification, indent=2, ensure_ascii=False),
            file_name="labtrace_verification_report.json",
            mime="application/json",
        )
        with st.expander("Full Verification JSON"):
            st.json(verification)


def _render_benchmark_tab() -> None:
    st.header("Dataset & Verification Benchmark")
    if FINAL_BENCHMARK.exists():
        bench = json.loads(FINAL_BENCHMARK.read_text(encoding="utf-8"))
        summary = bench["summary"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Labelled Files", summary["total_files"])
        c2.metric("Unique Images", summary["unique_images"])
        c3.metric("Validation FAILs Caught", summary["validation_status_counts"].get("FAIL", 0))
        c4.metric("Conflict Pairs Detected", summary["conflict_demo_status_counts"].get("CONFLICTS_FOUND", 0))

        st.subheader("Validation Status Breakdown (Ground Truth & Stress Samples)")
        st.bar_chart(
            pd.DataFrame(
                list(summary["validation_status_counts"].items()),
                columns=["Status", "Count"],
            ).set_index("Status")
        )

        st.subheader("Per-Sample Verification Results")
        st.dataframe(pd.DataFrame(bench["samples"]), use_container_width=True, hide_index=True)

        if bench.get("degradation_tests"):
            st.subheader("Image Quality Stress Test (Clean vs. Blurred / Rotated / Noisy)")
            st.dataframe(pd.DataFrame(bench["degradation_tests"]), use_container_width=True, hide_index=True)

        st.download_button(
            "Download Final Verification Benchmark JSON",
            data=json.dumps(bench, indent=2),
            file_name="final_verification_benchmark.json",
            mime="application/json",
        )
    else:
        st.warning("Run `python -m src.benchmark_verification` to generate reports/final_verification_benchmark.json.")


def main() -> None:
    st.title("🧪 LabTrace — Verifiable Scientific Extraction")
    st.caption("OCR → Structured Extraction → Independent Validation → Conflict Detection → Confidence & Evidence")

    page = st.sidebar.radio(
        "Navigation",
        ["Live Verify (Instant Demo)", "Live OCR & Extract", "Dataset & Benchmark"],
    )
    st.sidebar.divider()
    st.sidebar.caption("GENESIS 2.0 · NEBULA · CEV × ACM")

    if page == "Dataset & Benchmark":
        _render_benchmark_tab()
        return

    if page == "Live Verify (Instant Demo)":
        st.subheader("Instant Verification Demo (No Slow OCR Wait)")
        st.caption(
            "Select any labelled sample (including deliberately incorrect physics records) "
            "or a conflict pair to inspect Member 1 + Member 2 + Member 3 verification live."
        )
        demo_kind = st.radio(
            "Demo mode",
            ["Single dataset record", "Conflict pair (two extraction attempts)"],
            horizontal=True,
        )

        if demo_kind == "Single dataset record":
            gt_files = sorted(GT_DIR.glob("*.json"))
            selected_gt = st.selectbox("Choose sample", gt_files, format_func=lambda p: p.name)
            record = json.loads(selected_gt.read_text(encoding="utf-8"))
            img_path = RAW_DIR / f"{selected_gt.stem}.jpg"
            img_bytes = img_path.read_bytes() if img_path.exists() else None
            if img_bytes:
                st.image(img_bytes, width=520, caption=f"{img_path.name}")
            verification = verify_record(
                record,
                image=str(img_path) if img_path.exists() else None,
            )
            _render_verification_report(record, verification, image_bytes=img_bytes)
        else:
            conflict_files = sorted(CONFLICTS_DIR.glob("*.json")) if CONFLICTS_DIR.exists() else []
            if not conflict_files:
                st.warning("No conflict pair files found in dataset/conflicts/.")
                return
            selected_pair = st.selectbox("Choose conflict pair", conflict_files, format_func=lambda p: p.name)
            pair = json.loads(selected_pair.read_text(encoding="utf-8"))
            img_path = RAW_DIR / pair.get("image", "")
            img_bytes = img_path.read_bytes() if img_path.is_file() else None
            if img_bytes:
                st.image(img_bytes, width=520, caption=pair.get("description", ""))
            verification = verify_record(
                pair["attempt_a"],
                ocr_result=pair.get("ocr_a"),
                alternate_record=pair["attempt_b"],
                alternate_ocr_result=pair.get("ocr_b"),
                image=str(img_path) if img_path.is_file() else None,
                primary_name=pair.get("attempt_a_name", "raw"),
                alternate_name=pair.get("attempt_b_name", "processed"),
            )
            _render_verification_report(pair["attempt_a"], verification, image_bytes=img_bytes)
        return

    # Live OCR & Extract mode
    st.subheader("Live OCR Extraction & Verification")
    engine = st.sidebar.selectbox("OCR Engine", ["easyocr", "paddleocr", "trocr"], index=0)
    compare = st.sidebar.checkbox("Compare Raw vs. Preprocessed (Conflict Detection)", value=True)
    use_preprocess = st.sidebar.checkbox("Use preprocessing as primary pass", value=False)

    uploaded = st.file_uploader("Upload lab record image", type=["jpg", "jpeg", "png", "webp", "bmp"])
    samples = sorted(RAW_DIR.glob("*.jpg"))
    use_sample = st.checkbox("Use dataset sample instead of uploading", value=(uploaded is None))

    image_bytes: Optional[bytes] = None
    filename = ""
    expected = None
    if use_sample and samples:
        chosen = st.selectbox("Dataset image", samples, format_func=lambda p: p.name)
        image_bytes = chosen.read_bytes()
        filename = chosen.name
        label = GT_DIR / f"{chosen.stem}.json"
        if label.exists():
            expected = json.loads(label.read_text(encoding="utf-8"))
    elif uploaded is not None:
        image_bytes = uploaded.getvalue()
        filename = uploaded.name

    if image_bytes is None:
        st.info("Select a dataset sample or upload an image to start.")
        return

    st.image(image_bytes, width=520, caption=filename)
    if st.button("Run Extraction & Verification", type="primary"):
        with st.spinner(f"Running {engine} extraction and verification..."):
            with tempfile.TemporaryDirectory() as folder:
                tmp_path = Path(folder) / f"input{Path(filename).suffix.lower() or '.jpg'}"
                tmp_path.write_bytes(image_bytes)
                try:
                    record = process_image(
                        str(tmp_path),
                        preprocess=use_preprocess,
                        engine=engine,
                        include_ocr=True,
                        include_verification=True,
                        compare_modes=compare,
                    )
                    st.session_state["live_result"] = (record, image_bytes, expected)
                except Exception as exc:
                    st.error(f"Pipeline error: {exc}")

    if "live_result" in st.session_state:
        rec, img_b, exp = st.session_state["live_result"]
        _render_verification_report(rec, rec["verification"], image_bytes=img_b, expected=exp)


if __name__ == "__main__":
    main()

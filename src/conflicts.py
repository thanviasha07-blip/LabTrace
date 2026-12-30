"""Independent comparison of two extractions of the same scientific record.

No model and no ground truth. No correction or positional table-row guessing.
"""
from collections import Counter
from decimal import Decimal, InvalidOperation
import math
import re
import unicodedata


TEXT_FIELDS = ("experiment_name", "date", "aim", "result")
LIST_FIELDS = ("equipment", "method", "calculations", "precautions", "errors")
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def _norm(text):
    # Case and mathematical signs matter in scientific notation.
    return " ".join(unicodedata.normalize("NFKC", text).split()) if isinstance(text, str) else ""


def _missing(value):
    return value is None or (isinstance(value, (str, list)) and not value)


def _unit(header):
    # Only exact, explicit unit suffixes, no cross-unit conversion.
    m = re.search(r"(?:\(\s*([A-Za-zΩµμ]+\d?)\s*\)|/([A-Za-zΩµμ]+\d?))\s*$", header)
    return (m.group(1) or m.group(2)) if m else None


def _numeric(value, unit=None):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        return None
    text = _norm(str(value))
    if unit:
        text = re.sub(r"\s*" + re.escape(unit) + r"\s*$", "", text)
    if not re.fullmatch(NUMBER, text):
        return None
    try:
        n = Decimal(text)
    except InvalidOperation:
        return None
    return n if n.is_finite() else None


def _canonical(value, *, numeric=False, unit=None, unordered=False):
    if isinstance(value, str) and not _norm(value):
        return ("missing", None)
    if _missing(value):
        return ("missing", None)
    if numeric:
        n = _numeric(value, unit)
        if n is not None:
            return ("number", n)
    if isinstance(value, str):
        return ("text", _norm(value))
    if isinstance(value, list):
        items = tuple(_canonical(v) for v in value)
        return ("list", tuple(sorted(items, key=repr)) if unordered else items)
    return ("other", repr(value))


def _informative(header):
    return bool(header and not re.fullmatch(r"(?:column|col)\s*\d+|unnamed(?:\s*:\s*\d+)?", header, re.I))


def _table_info(table, index):
    if not isinstance(table, dict) or not isinstance(table.get("columns"), list):
        return None
    columns = [_norm(h) for h in table["columns"]]
    counts = Counter(columns)
    unique = {h: i for i, h in enumerate(columns) if _informative(h) and counts[h] == 1}
    return {
        "table": table,
        "index": index,
        "title": _norm(table.get("title")),
        "headers": columns,
        "columns": unique,
        "signature": tuple(sorted(columns)) if len(unique) == len(columns) and len(columns) >= 2 else None,
    }


def _key_rank(header):
    # Explicit identifiers first; explicit independent-variable labels next.
    if re.fullmatch(r"(?:s\s*\.?\s*no\.?|sn|serial(?:\s*(?:no\.?|number))?|"
                    r"reading(?:\s*(?:no\.?|number))?|trial(?:\s*(?:no\.?|number))?)",
                    header, re.I):
        return 0
    if re.fullmatch(r"(?:target\s+length|length(?:\s+of\s+the\s+pendulum)?|wavelength)"
                    r"\s*(?:\([^)]*\)|/[A-Za-z]+)?", header, re.I):
        return 1
    if re.fullmatch(r"L\s*(?:\(cm\)|\(m\)|/cm|/m)", header):
        return 1
    return None


def detect_conflicts(left, right, *, left_name="raw", right_name="processed", row_key_headers=()):
    """Compare two attempts for the same observation; return a JSON report.

    row_key_headers optionally supplies caller-confirmed *header names* that
    identify rows. Blank, duplicate or missing row keys never authorize a
    positional match. Caller must ensure both inputs concern the same record.
    """
    if not isinstance(left, dict) or not isinstance(right, dict):
        raise ValueError("Both extraction records must be dictionaries.")
    if not left_name or not right_name or left_name == right_name:
        raise ValueError("Comparison attempt names must be distinct and nonempty.")
    if isinstance(row_key_headers, str):
        raise ValueError("row_key_headers must be a sequence of header names, not a string.")
    manual_keys = {_norm(h) for h in row_key_headers if isinstance(h, str) and _norm(h)}

    conflicts = []
    issues = []
    compared = 0
    matched_tables = 0
    matched_rows = 0
    matched_cells = 0
    missing_both = 0

    def observation(name, path, value):
        # This is the extracted field, not original OCR-box provenance.
        if isinstance(value, float) and not math.isfinite(value):
            value = repr(value)
        return {"attempt": name, "field_path": path, "value": value}

    def conflict(code, reason, lp, lv, rp, rv, **details):
        conflicts.append({
            "conflict_id": f"C{len(conflicts)+1:04d}",
            "type": code,
            "reason": reason,
            "status": "REVIEW_REQUIRED",
            "observations": [observation(left_name, lp, lv),
                             observation(right_name, rp, rv)],
            **details,
        })

    def issue(code, reason, **details):
        issues.append({"type": code, "reason": reason, **details})

    def compare(lp, lv, rp, rv, *, numeric=False, unit=None, unordered=False, **details):
        nonlocal compared, missing_both
        a = _canonical(lv, numeric=numeric, unit=unit, unordered=unordered)
        b = _canonical(rv, numeric=numeric, unit=unit, unordered=unordered)
        if a[0] == b[0] == "missing":
            missing_both += 1
            return False
        compared += 1
        if a == b:
            return True
        if "missing" in (a[0], b[0]):
            code, reason = "MISSING_VALUE", "One attempt has no value for this field."
        elif a[0] == b[0] == "number":
            code, reason = "NUMERIC_DISAGREEMENT", "Matched measurements have different numerical values."
        elif "number" in (a[0], b[0]):
            code, reason = "VALUE_FORMAT_DISAGREEMENT", "Numeric reading in one attempt has a nonnumeric counterpart."
        elif "list" in (a[0], b[0]):
            code, reason = "LIST_DISAGREEMENT", "The extracted lists differ; individual items were not positionally matched."
        else:
            code, reason = "TEXT_DISAGREEMENT", "The extracted field text differs; semantic correctness is unknown."
        conflict(code, reason, lp, lv, rp, rv, **details)
        return True

    for field in TEXT_FIELDS:
        compare(field, left.get(field), field, right.get(field))
    for field in LIST_FIELDS:
        compare(field, left.get(field), field, right.get(field), unordered=(field == "equipment"))

    lt, rt = left.get("tables"), right.get("tables")
    if not isinstance(lt, list) or not isinstance(rt, list):
        issue("TABLES_UNAVAILABLE", "One or both attempts do not contain a valid tables list.")
    else:
        if len(lt) != len(rt):
            conflict("TABLE_COUNT_DISAGREEMENT", "The attempts extracted different numbers of tables.",
                     "tables", len(lt), "tables", len(rt))

        left_infos = [t for i, v in enumerate(lt) if (t := _table_info(v, i)) is not None]
        right_infos = [t for i, v in enumerate(rt) if (t := _table_info(v, i)) is not None]
        if len(left_infos) != len(lt) or len(right_infos) != len(rt):
            issue("MALFORMED_TABLE", "At least one table lacks an interpretable column list.")

        pairs = []
        used_l, used_r = set(), set()

        def match_by(key, basis, require_titles_compatible=False):
            left_counts = Counter(t[key] for t in left_infos if t[key])
            right_counts = Counter(t[key] for t in right_infos if t[key])
            for a in left_infos:
                value = a[key]
                if a["index"] in used_l or not value or left_counts[value] != 1 or right_counts[value] != 1:
                    continue
                b = next(t for t in right_infos if t[key] == value)
                if b["index"] in used_r:
                    continue
                if require_titles_compatible and a["title"] and b["title"] and a["title"] != b["title"]:
                    continue
                pairs.append((a, b, basis))
                used_l.add(a["index"])
                used_r.add(b["index"])

        match_by("title", "unique_exact_title")
        match_by("signature", "unique_exact_informative_header_set", require_titles_compatible=True)

        unmatched_l = [t for t in left_infos if t["index"] not in used_l]
        unmatched_r = [t for t in right_infos if t["index"] not in used_r]
        if unmatched_l or unmatched_r:
            issue("TABLE_ALIGNMENT_UNCERTAIN",
                  "Some tables cannot be safely matched by unique title or informative headers.",
                  left_tables=[{"index": t["index"], "title": t["title"], "headers": t["headers"]} for t in unmatched_l],
                  right_tables=[{"index": t["index"], "title": t["title"], "headers": t["headers"]} for t in unmatched_r])

        for a, b, basis in pairs:
            matched_tables += 1
            ap, bp = f"tables[{a['index']}]", f"tables[{b['index']}]"
            alignment = {"table_alignment": basis}
            compare(ap + ".title", a["table"].get("title"), bp + ".title",
                    b["table"].get("title"), **alignment)

            ca, cb = a["columns"], b["columns"]
            shared = set(ca) & set(cb)
            if Counter(a["headers"]) != Counter(b["headers"]):
                conflict("COLUMN_SET_DISAGREEMENT", "Matched tables have different extracted headers.",
                         ap + ".columns", a["table"]["columns"], bp + ".columns", b["table"]["columns"],
                         **alignment)
            if len(ca) != len(a["headers"]) or len(cb) != len(b["headers"]):
                issue("HEADER_ALIGNMENT_UNCERTAIN", "Duplicate, blank or placeholder headers were excluded.",
                      left_table=ap, right_table=bp)
            ra, rb = a["table"].get("rows"), b["table"].get("rows")
            if not isinstance(ra, list) or not isinstance(rb, list):
                issue("ROWS_UNAVAILABLE", "A matched table has a malformed rows list.", left_table=ap, right_table=bp)
                continue
            if len(ra) != len(rb):
                conflict("ROW_COUNT_DISAGREEMENT", "Matched tables have different numbers of extracted rows.",
                         ap + ".rows", len(ra), bp + ".rows", len(rb), **alignment)
            if not ra and not rb:
                issue("EMPTY_MATCHED_TABLE", "Both matched tables have no data rows.", left_table=ap, right_table=bp)
                continue
            if not shared:
                issue("NO_COMMON_HEADERS", "No uniquely identifiable common columns.", left_table=ap, right_table=bp)
                continue

            def index_rows(rows, info, key):
                idx = info["columns"][key]
                indexed = {}
                for ri, row in enumerate(rows):
                    if not isinstance(row, list) or len(row) != len(info["headers"]):
                        return None
                    raw = row[idx]
                    k = _canonical(raw, numeric=True, unit=_unit(key))
                    # Automatically chosen serial/independent-variable keys
                    # must actually be numeric; a human-confirmed key may be text.
                    allowed = ("number", "text") if key in manual_keys else ("number",)
                    if k[0] not in allowed or k in indexed:
                        return None
                    indexed[k] = (ri, row, raw)
                return indexed

            key_candidates = []
            for header in shared:
                rank = _key_rank(header)
                if header in manual_keys:
                    rank = -1
                elif manual_keys and manual_keys.intersection(shared):
                    continue
                if rank is not None:
                    key_candidates.append((rank, header))
            valid_keys = []
            for rank, header in sorted(key_candidates):
                ai, bi = index_rows(ra, a, header), index_rows(rb, b, header)
                if ai is not None and bi is not None:
                    valid_keys.append((rank, header, ai, bi))
            if not valid_keys or (len(valid_keys)>1 and valid_keys[0][0]==valid_keys[1][0]):
                issue("ROW_ALIGNMENT_UNCERTAIN",
                      "No unique, unambiguous shared row identifier; numeric rows were not matched by position.",
                      left_table=ap, right_table=bp, candidate_keys=sorted(h for _,h in key_candidates))
                continue

            rank, key, ai, bi = valid_keys[0]
            key_alignment = {**alignment, "row_key_header": key,
                             "row_alignment": "caller_confirmed_key" if rank == -1 else "unique_explicit_key"}
            left_only = [v[2] for k,v in ai.items() if k not in bi]
            right_only = [v[2] for k,v in bi.items() if k not in ai]
            if left_only or right_only:
                conflict("ROW_KEY_SET_DISAGREEMENT",
                         "The matched table has identifiers missing from the other attempt; unmatched rows were not compared.",
                         ap + ".rows", left_only, bp + ".rows", right_only, **key_alignment)

            for k,(ar, av, raw_key) in ai.items():
                if k not in bi:
                    continue
                br, bv, _ = bi[k]
                matched_rows += 1
                for h in sorted(shared - {key}, key=lambda h: ca[h]):
                    x, y = ca[h], cb[h]
                    if compare(f"{ap}.rows[{ar}][{x}]", av[x], f"{bp}.rows[{br}][{y}]", bv[y],
                               numeric=True, unit=_unit(h), column_header=h, row_key=raw_key, **key_alignment):
                        matched_cells += 1

    counts = Counter(c["type"] for c in conflicts)
    if conflicts:
        status = "CONFLICTS_FOUND"
    elif issues:
        status = "INCONCLUSIVE"
    elif compared:
        status = "AGREEMENT"
    else:
        status = "NOT_APPLICABLE"
    return {
        "status": status,
        "review_required": status != "AGREEMENT",
        "attempts": [left_name, right_name],
        "summary": {
            "conflict_count": len(conflicts),
            "alignment_issue_count": len(issues),
            "compared_fields": compared,
            "matched_tables": matched_tables,
            "matched_rows": matched_rows,
            "matched_cells": matched_cells,
            "both_missing_skipped": missing_both,
            "by_type": dict(counts),
        },
        "conflicts": conflicts,
        "alignment_issues": issues,
    }


compare_records = detect_conflicts

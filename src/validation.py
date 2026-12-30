"""Deterministic validation for LabTrace records, independent of OCR/LLMs.

Column roles come from the extracted headers, never the reference dataset.
Values are never corrected here. Paths are relative to the input record.
"""
import math
import re
import unicodedata
from numbers import Real
from difflib import SequenceMatcher


def _header(value):
    return unicodedata.normalize("NFKC", value or "").strip() if isinstance(value, str) else ""


def _compact(value):
    return re.sub(r"\s+", "", _header(value).lower()).replace("×", "*").replace("²", "2")


def _number(value, unit=None):
    if isinstance(value, bool):
        return None
    # Accept only a literal, matching unit suffix. Never repair digits or punctuation.
    if isinstance(value, str) and unit:
        value = re.sub(r"\s*" + re.escape(unit) + r"\s*$", "", _header(value)).strip()
    if isinstance(value, Real):
        try:
            value = float(value)
        except (ValueError, OverflowError):
            return None
    elif isinstance(value, str) and re.fullmatch(
        r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", value.strip()
    ):
        value = float(value)
    else:
        return None
    return value if math.isfinite(value) else None


def _similar(word, target, threshold=0.76):
    return SequenceMatcher(None, word.lower(), target.lower()).ratio() >= threshold


def _has_word(text, target, threshold=0.76):
    return any(_similar(w, target, threshold) for w in re.findall(r"[A-Za-z]+", text))


def _seconds(header):
    return bool(re.search(r"\(\s*s\s*\)|/s\b|\bseconds?\b", header, re.I)) and not bool(
        re.search(r"\b(?:ms|min|minutes?|hours?|milliseconds?)\b", header, re.I)
    )


def _one(headers, predicate):
    indices = [i for i, h in enumerate(headers) if predicate(h)]
    return indices[0] if len(indices) == 1 else None


def _status(checks):
    for status in ("FAIL", "WARNING", "PASS"):
        if any(c["status"] == status for c in checks):
            return status
    return "NOT_APPLICABLE"


def validate_record(record):
    """Return a JSON-compatible report; never mutate record or read ground truth."""
    checks = []

    def add(rule, status, message, paths=(), **details):
        checks.append(dict(rule_id=rule, status=status, message=message,
                           field_paths=list(paths), **details))

    def finish():
        scientific = [c for c in checks if not c["rule_id"].startswith("GEN")]
        general = [c for c in checks if c["rule_id"].startswith("GEN")]
        # A shape check is not a scientific verification.
        overall = _status(checks)
        unverified = [c for c in general if c["rule_id"] == "GEN005"]
        if overall == "PASS" and (not scientific or unverified):
            overall = "WARNING"
        return {
            "status": overall,
            "structural_status": _status(general),
            "scientific_status": _status(scientific),
            "review_required": overall != "PASS",
            "coverage": {
                "definite_checks": sum(c.get("mapping_status") == "explicit" for c in scientific),
                "tentative_checks": sum(c.get("mapping_status") == "tentative" for c in scientific),
                "tables_without_scientific_checks": len(unverified)
            },
            "failed_rules": sorted({c["rule_id"] for c in checks if c["status"] == "FAIL"}),
            "summary": {s: sum(c["status"] == s for c in checks)
                        for s in ("PASS", "FAIL", "WARNING", "NOT_APPLICABLE")},
            "checks": checks,
        }

    if not isinstance(record, dict):
        add("GEN001", "FAIL", "Record must be an object.")
        return finish()

    for key in ("experiment_name", "date", "aim", "result"):
        if record.get(key) is not None and not isinstance(record[key], str):
            add("GEN001", "FAIL", f"{key} must be text or null.", [key])
    for key in ("equipment", "method", "calculations", "precautions", "errors"):
        if key in record and not isinstance(record[key], list):
            add("GEN001", "FAIL", f"{key} must be a list.", [key])

    tables = record.get("tables")
    if not isinstance(tables, list):
        add("GEN001", "FAIL", "tables must be a list.", ["tables"])
        return finish()
    if not tables:
        add("GEN003", "NOT_APPLICABLE", "No tables available; scientific table checks skipped.", ["tables"])
        return finish()

    for ti, table in enumerate(tables):
        base = f"tables[{ti}]"
        if not isinstance(table, dict):
            add("GEN001", "FAIL", "Table must be an object.", [base])
            continue
        columns = table.get("columns")
        rows = table.get("rows")
        if not isinstance(columns, list) or not isinstance(rows, list):
            add("GEN001", "FAIL", "Table columns and rows must be lists.", [base])
            continue
        if not columns or not rows:
            add("GEN002", "WARNING", "Table has no columns or data rows.", [base])
            continue
        if any(not isinstance(c, str) or not c.strip() for c in columns):
            add("GEN001", "FAIL", "Headers must be non-empty strings.", [base + ".columns"])
            continue

        headers = [_header(c) for c in columns]
        compact = [_compact(c) for c in headers]
        title = _header(table.get("title"))
        good_rows = []
        for ri, row in enumerate(rows):
            rowpath = f"{base}.rows[{ri}]"
            if not isinstance(row, list) or len(row) != len(columns):
                add("GEN003", "FAIL", "Row width does not match header count.",
                    [rowpath], expected=len(columns),
                    observed=len(row) if isinstance(row, list) else None)
                continue
            good_rows.append((ri, row))
            for ci, value in enumerate(row):
                path = f"{rowpath}[{ci}]"
                if value is None or (isinstance(value, str) and not value.strip()):
                    add("GEN002", "WARNING", "Cell is missing or unreadable.", [path])
                elif (not isinstance(value, (str, Real)) or isinstance(value, bool)
                      or (isinstance(value, Real) and _number(value) is None)):
                    add("GEN001", "FAIL", "Cell must contain finite numeric or textual data.", [path])
        if len(good_rows) == len(rows):
            add("GEN003", "PASS", "All row widths match the headers.", [base])

        def find(predicate):
            return _one(headers, predicate)

        def formula(expr):
            matches = [i for i, h in enumerate(compact) if expr in h]
            return matches[0] if len(matches) == 1 else None

        def compare(rule, description, inputs, output, function, tolerance, relative=0.0,
                    units=None, tentative_reason=None):
            """Apply one declared relation to each valid-width row."""
            if output is None or not inputs or any(i is None for i in inputs):
                return
            indices = list(inputs) + [output]
            if len(set(indices)) != len(indices):
                return
            unit_list = units or [None] * len(indices)
            context = {
                "relation": description,
                "mapping_status": "tentative" if tentative_reason else "explicit",
                "header_evidence": [
                    {"field_path": f"{base}.columns[{i}]", "source_text": columns[i]}
                    for i in indices
                ]
            }
            if tentative_reason:
                context["mapping_reason"] = tentative_reason
            for ri, row in good_rows:
                indices = list(inputs) + [output]
                paths = [f"{base}.rows[{ri}][{i}]" for i in indices]
                raw = [row[i] for i in indices]
                numbers = [_number(v, unit) for v, unit in zip(raw, unit_list)]
                if any(v is None for v in numbers):
                    missing = any(v is None or (isinstance(v, str) and not v.strip()) for v in raw)
                    add(rule, "WARNING" if missing or tentative_reason else "FAIL",
                        "Required measurement missing." if missing else "Required measurement is not numeric in the declared unit.",
                        paths, **context)
                    continue
                try:
                    expected = function(*numbers[:-1])
                except ZeroDivisionError:
                    add("GEN004", "WARNING", "Required calculation has a zero denominator; cannot verify.",
                        paths, relation=description, affected_rule=rule)
                    add(rule, "WARNING", "Relation is undefined for these values.", paths, **context)
                    continue
                except (OverflowError, ValueError):
                    add(rule, "WARNING", "Calculation unavailable for these values.", paths, **context)
                    continue
                actual = numbers[-1]
                if not math.isfinite(expected):
                    add(rule, "WARNING", "Calculated value is not finite.", paths, **context)
                    continue
                allowed = max(tolerance, abs(expected) * relative)
                residual = abs(actual - expected)
                passed = residual <= allowed + 1e-12
                if not math.isfinite(residual):
                    add(rule, "WARNING", "Residual exceeds finite numeric range.", paths, **context)
                    continue
                outcome = "PASS" if passed else "FAIL"
                message = (f"{description}: observed {actual:g}, expected {expected:.8g} "
                           f"(allowed difference {allowed:.6g}).")
                if tentative_reason:
                    message = f"Tentative interpretation; arithmetic would {outcome.lower()}. {message}"
                add(rule, "WARNING" if tentative_reason else outcome,
                    message, paths, **context, arithmetic_outcome=outcome, expected=expected,
                    observed=actual, tolerance=allowed, absolute_error=residual)

        # Pendulum: explicit count, not inferred from the experiment name.
        # Full phrase or unambiguous uppercase T with second units.
        period = find(lambda h: bool(re.fullmatch(r"T\s*(?:\(s\)|/s)", h)) or
                      bool(re.search(r"\b(?:time\s+period|period\s+T|time\s+for\s+one\s+oscillation)\b", h, re.I))
                      and not re.search(r"\d+\s*(?:oscillations|swings)", h, re.I))
        time_columns = []
        for ci, h in enumerate(headers):
            match = re.search(r"\b(\d+)\s*(?:complete\s+)?(?:oscillations?|swings?)\b", h, re.I)
            if match and int(match.group(1)) > 0:
                # Require explicit seconds in the timing header.
                has_seconds = bool(re.search(r"\(\s*s\s*\)|/s\b|\bseconds?\b", h, re.I))
                has_other_unit = bool(re.search(r"\b(?:ms|min|minutes?|hours?|milliseconds?)\b", h, re.I))
                if has_seconds and not has_other_unit:
                    time_columns.append((ci, int(match.group(1))))
        if period is not None and time_columns and re.search(
            r"\(\s*s\s*\)|/s\b|\bseconds?\b", headers[period], re.I
        ):
            counts = {n for _, n in time_columns}
            averages = [(i, n) for i, n in time_columns if re.search(r"\b(?:mean|average|avg)\b", headers[i], re.I)]
            trials = [(i, n) for i, n in time_columns if not re.search(r"\b(?:mean|average|avg)\b", headers[i], re.I)]
            if len(counts) == 1:
                n = next(iter(counts))
                if len(averages) == 1:
                    compare("PEN001", f"T = mean time / {n}", [averages[0][0]], period,
                            lambda t: t/n, 0.015, units=["s", "s"])
                elif len(averages) == 0:
                    compare("PEN001", f"T = mean trial time / {n}",
                            [i for i, _ in trials], period, lambda *ts: sum(ts)/len(ts)/n, 0.015,
                            units=["s"]*(len(trials)+1))
            else:
                add("PEN001", "WARNING", "Oscillation counts conflict in column headers.", [base + ".columns"])

        # Independent arithmetic checks when labels explicitly state a mean or square.
        mean_time = find(lambda h: bool(re.search(r"\b(?:mean\s+time|time.*(?:average|avg))\b", h, re.I)))
        trial_seconds = [i for i, h in enumerate(headers)
                         if re.search(r"(?:time\s+reading\s*[12]|\bt[12]\b)", h, re.I)
                         and re.search(r"\(\s*s\s*\)|/s\b|\bseconds?\b", h, re.I)
                         and i != mean_time]
        if len(trial_seconds) == 2 and mean_time is not None and re.search(
            r"\(\s*s\s*\)|/s\b|\bseconds?\b", headers[mean_time], re.I
        ):
            compare("PEN002", "Mean time = (t1 + t2) / 2", trial_seconds, mean_time,
                    lambda a, b: (a+b)/2, 0.015, units=["s", "s", "s"])
        squared = find(lambda h: bool(re.match(r"^T\s*\^?2\b", h)) and
                       bool(re.search(r"\(\s*s\^?2\s*\)|/s\^?2\b", h, re.I)))
        if period is not None and squared is not None and re.search(
            r"\(\s*s\s*\)|/s\b|\bseconds?\b", headers[period], re.I
        ):
            compare("PEN003", "T squared = T × T", [period], squared, lambda t: t*t, 0.04, units=["s", "s2"])

        # Lens: use the explicitly printed sum/product/ratio convention.
        u = find(lambda h: bool(re.search(r"^(?:object\s+distance\b|u\s*\(?\s*cm\b)", h, re.I)) and "cm" in h.lower())
        v = find(lambda h: bool(re.search(r"^(?:image\s+distance\b|v\s*\(?\s*cm\b)", h, re.I)) and "cm" in h.lower())
        sum_col = formula("u+v")
        prod_col = find(lambda h: "u*v" in _compact(h) or bool(re.match(r"^[yp]=uv(?:\(|$)", _compact(h))))
        focal = find(lambda h: bool(re.match(r"^f=(?:y/x|p/q)(?:\(|$)", _compact(h))))
        if u is not None and v is not None:
            compare("LEN001", "Sum = u + v", [u, v], sum_col, lambda a,b: a+b, 0.15, units=["cm", "cm", "cm"])
            compare("LEN002", "Product = u × v", [u, v], prod_col, lambda a,b: a*b, 1.0, 0.002, units=["cm", "cm", "cm2"])
            if sum_col is not None and prod_col is not None:
                compare("LEN003", "Focal length = product / sum", [prod_col, sum_col], focal,
                        lambda p,s: p/s, 0.06, units=["cm2", "cm", "cm"])

        # Vernier: use explicit least count in cm, never assume an instrument LC.
        msr = find(lambda h: bool(re.search(r"\b(?:MSR|main\s+scale\s+reading)\b", h, re.I)) and "cm" in h.lower())
        coincidence = find(lambda h: bool(re.search(r"\bvernier\s+coincidence\b", h, re.I)))
        fractional = find(lambda h: ("n*lc" in _compact(h) or "nxlc" in _compact(h)) and "cm" in h.lower())
        total = find(lambda h: "a+b" in _compact(h) and "cm" in h.lower())
        lc = re.search(r"\bLC\s*=\s*(\d+(?:\.\d+)?)\s*cm\b", title, re.I)
        if coincidence is not None and fractional is not None:
            if lc and float(lc.group(1)) > 0:
                least_count = float(lc.group(1))
                compare("VER001", "Fractional reading = n × least count", [coincidence], fractional,
                        lambda n: n*least_count, 0.005, units=[None, "cm"])
            else:
                add("VER001", "WARNING", "Least count in centimetres is not explicit in the table title.",
                    [base + ".title"])
        compare("VER002", "Total reading = main scale + fractional reading", [msr, fractional],
                total, lambda a,b: a+b, 0.005, units=["cm", "cm", "cm"])

        # Electrical: explicit A/mA headers or corrected readings only.
        def current(h):
            return bool(re.search(r"\b(?:current|ammeter)\b", h, re.I)) and not re.search(r"\bobserved\b", h, re.I)
        amps = find(lambda h: current(h) and bool(re.search(r"\(\s*(?:A|ampere(?:s)?)\s*\)", h, re.I)))
        ma = find(lambda h: current(h) and bool(re.search(r"\(\s*mA\s*\)", h, re.I)))
        volt = find(lambda h: bool(re.search(r"\b(?:voltage|voltmeter)\b", h, re.I)) and
                    bool(re.search(r"\(\s*(?:V|volt(?:s)?)\s*\)", h, re.I)) and
                    not re.search(r"\bobserved\b", h, re.I))
        resistance = find(lambda h: "v/i=r" in _compact(h) or "r=v/i" in _compact(h))
        compare("OHM001", "Current (A) = current (mA) / 1000", [ma], amps,
                lambda i: i/1000, 0.001, units=["mA", "A"])
        if amps is not None:
            compare("OHM002", "Resistance = voltage / current (A)", [volt, amps], resistance,
                    lambda v,i: v/i, 0.05, 0.01, units=["V", "A", "Ω"])


        # Header-only, tentative pendulum recovery. No numeric evidence is used
        # to pick a mapping. Ambiguous candidates are not silently accepted.
        def has_relation(rule):
            return any(c["rule_id"] == rule and any(
                path.startswith(base + ".") for path in c["field_paths"]
            ) for c in checks)

        context_text = " ".join([_header(record.get("experiment_name")), title] + headers)
        pendulum_hint = (_has_word(context_text, "pendulum", 0.80)
                         or ("simple" in context_text.lower() and
                             _has_word(context_text, "pendulum", 0.58)))
        if not has_relation("PEN001") and pendulum_hint:
            timing_candidates = []
            for ci, h in enumerate(headers):
                if not _seconds(h):
                    continue
                # The count is read from the header, never inferred from ratios.
                match = re.search(r"(?<![A-Za-z0-9])([0-9][0-9oO]*)\s*([A-Za-z]+)", h)
                if not match:
                    continue
                digits, word = match.groups()
                tail = h[match.end():]
                if (_similar(word, "swings") or _similar(word, "oscillations")
                        or (_similar(word, "complete") and _has_word(tail, "oscillations"))):
                    try:
                        n = int(digits.replace("o","0").replace("O","0"))
                    except ValueError:
                        continue
                    if n > 0:
                        timing_candidates.append((ci, n))
            if timing_candidates and len({n for _, n in timing_candidates}) == 1:
                n = timing_candidates[0][1]
                t_indices = [i for i,_ in timing_candidates]
                # A damaged mean-time label can be a candidate only if unique.
                mean_candidates = [i for i,h in enumerate(headers) if i not in t_indices
                                   and any(_similar(w, "average", .80) or _similar(w, "mean", .80)
                                           for w in re.findall(r"[A-Za-z]+", h))
                                   and not re.search(r"\b(?:ms|min|minutes?)\b", h, re.I)]
                if period is not None and _seconds(headers[period]):
                    candidate_period = period
                else:
                    # An unidentified single-letter time quantity is a hypothesis,
                    # not a confirmed period; require a unique other time column.
                    candidates = [i for i,h in enumerate(headers) if i not in t_indices
                                  and bool(re.fullmatch(r"[A-Za-z]\s*(?:\(s\)|/s)", h))]
                    candidate_period = candidates[0] if len(candidates) == 1 else None
                if candidate_period is not None:
                    candidate_inputs = (mean_candidates if len(mean_candidates)==1 else
                                        t_indices if not mean_candidates and len(t_indices)==1 else [])
                    if candidate_inputs:
                        compare("PEN001", f"T = candidate timing / {n}", candidate_inputs,
                                candidate_period, lambda *ts: sum(ts)/len(ts)/n, 0.015,
                                units=["s"]*(len(candidate_inputs)+1),
                                tentative_reason=("Pendulum context and timing labels suggest a period "
                                                  "relation, but count/header or timing role needs human confirmation."))

        # Lens sum recovery: an explicit u+v header, two independently
        # recognizable distance labels, and a consistent cm context are needed.
        if not has_relation("LEN001") and sum_col is not None and "cm" in headers[sum_col].lower():
            obj = find(lambda h: _has_word(h, "object") and _has_word(h, "distance")
                       and bool(re.search(r"\bcm\b", h, re.I)))
            img = find(lambda h: _has_word(h, "image", .85) and _has_word(h, "distance")
                       and bool(re.search(r"\b(?:cm|em|cn)\b", h, re.I))
                       and not re.search(r"\b(?:mm|km|m|inches?|feet)\b", h, re.I))
            if obj is not None and img is not None:
                compare("LEN001", "Sum = object distance + image distance", [obj,img], sum_col,
                        lambda a,b: a+b, 0.15, units=["cm","cm","cm"],
                        tentative_reason=("Distance labels or unit text are OCR-damaged; "
                                          "the explicitly printed u+v expression supports this candidate mapping."))

        # Repeated electrical sections: pair only adjacent explicitly named
        # milliamp/amp columns preceded by a voltage header. This prevents a
        # cross-group pairing when two resistor tables were merged.
        if not has_relation("OHM001"):
            def ma_label(h):
                return re.fullmatch(r"(?:current\s*)?\(?\s*mA\s*\)?", h, re.I) is not None
            def a_label(h):
                return re.fullmatch(r"(?:current\s*)?\(?\s*A\s*\)?", h, re.I) is not None
            for ci in range(1, len(headers)-1):
                if (ma_label(headers[ci]) and a_label(headers[ci+1])
                        and re.match(r"^voltage\b", headers[ci-1], re.I)):
                    compare("OHM001", "Current (A) = adjacent current (mA) / 1000",
                            [ci], ci+1, lambda i:i/1000, 0.001, units=["mA","A"])

        # Format checks for clearly declared wavelength data, without assuming
        # any relation between wavelength and absorbance values.
        wavelength = find(lambda h: bool(re.fullmatch(r"wavelength\s*\(nm\)", h, re.I)))
        if wavelength is not None:
            for ri,row in good_rows:
                value = row[wavelength]
                if value is not None and _number(value, "nm") is None:
                    add("GEN006", "FAIL", "Wavelength is not a numeric value in nanometres.",
                        [f"{base}.rows[{ri}][{wavelength}]"])

        # No rule can certify a record just because a table is rectangular.
        if not any(not c["rule_id"].startswith("GEN")
                   and any(p.startswith(base + ".") for p in c["field_paths"])
                   for c in checks):
            add("GEN005", "NOT_APPLICABLE", "No supported scientific relation could be established from these headers.",
                [base + ".columns"])

    return finish()

"""Layout-first extraction of lab records from existing OCR output.

The OCR engine stays responsible for recognizing characters. This module
does not consult ground truth, invent missing measurements or use a model.
Table captions are optional; repeated spatially aligned rows supply evidence.
"""
import math
import re
from difflib import SequenceMatcher
from statistics import median

from src.schema import create_empty_record


HEADINGS = {
    "experiment_name": ["experiment name", "experiment title", "experiment", "title"],
    "date": ["date"],
    "_ignore": [
        "theory", "principle", "circuit diagram", "diagram",
        "experimental setup", "graph", "teacher signature", "teacher's signature",
    ],
    "aim": ["aim", "objective"],
    "equipment": ["equipment", "apparatus", "materials", "materials required"],
    "method": ["method", "procedure"],
    "calculations": ["calculations", "calculation", "formula", "formulae"],
    "result": ["result", "conclusion"],
    "precautions": ["precautions", "precaution"],
    "errors": ["errors", "sources of error", "source of error"],
    "tables": [
        "observations", "observation", "results", "observation table",
        "data table", "data tables", "table", "observation tables",
    ],
}

_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|[o0]ct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?)"
)
_DATE_RE = re.compile(
    rf"\b\d{{1,2}}\s+{_MONTH}\b(?:\s+\d{{4}})?"
    r"|\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b",
    re.IGNORECASE,
)
_EXPERIMENT_NUMBER = re.compile(
    r"^experiment\s*(?:no\.?\s*)?[:#.-]?\s*\d+\s*$", re.I
)
_STEP = re.compile(r"^\d{1,2}(?:\s*[.)_\-](?:\s+|(?=[A-Za-z]))|\s+(?=[A-Za-z]))(.+)$")
_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
# Numeric-looking readings may include units, a small OCR error, or an
# expression. This is evidence of a table, not permission to change a value.
_NUMERIC_START = re.compile(r"^[=+\-−~]?\s*(?:\d|\.\d)")


def normalize_heading(text):
    return re.sub(r"[^a-z]", "", text.lower().replace("4", "a"))


def candidate_heading_prefix(line):
    return " ".join(line.split()[:3])


def detect_heading(line, fuzzy=True):
    """Classify explicit headings, with guarded fuzzy matching for OCR noise."""
    line = line.strip()
    if not line:
        return None, line
    if _EXPERIMENT_NUMBER.fullmatch(line):
        return "_experiment_number", ""

    # A colon/dash is optional for exact headings. Check longer aliases first.
    aliases = sorted(
        [(alias, field) for field, names in HEADINGS.items() for alias in names],
        key=lambda item: len(item[0]), reverse=True,
    )
    for alias, field in aliases:
        pattern = rf"^{re.escape(alias)}(?=$|\s|[:\-–—])"
        match = re.match(pattern, line, re.I)
        if match:
            return field, line[match.end():].lstrip(" :-–—")

    if not fuzzy:
        return None, line

    words = line.split()
    if len(words) > 1 and len(normalize_heading(words[0])) >= 4:
        similarity = SequenceMatcher(None, normalize_heading(words[0]), "table").ratio()
        if similarity >= 0.80 and (
            re.match(r"^\d", words[1])
            or SequenceMatcher(None, normalize_heading(words[1]), "for").ratio() >= 0.65
        ):
            return "tables", " ".join(words[1:])
    best = {}
    for alias, field in aliases:
        n = len(alias.split())
        if len(words) < n:
            continue
        prefix = " ".join(words[:n])
        candidate = normalize_heading(prefix)
        if not candidate:
            continue
        score = SequenceMatcher(None, candidate, normalize_heading(alias)).ratio()
        # Avoid fuzzy matching arbitrary starts of long paragraphs.
        if len(words) == n:
            threshold = 0.55 if field == "tables" and n == 1 and len(candidate) >= 5 else 0.72
        elif ":" in prefix or (n < len(words) and words[n] == ":"):
            threshold = 0.65
        else:
            threshold = 0.82
        if score >= threshold and score > best.get(field, (0, ""))[0]:
            best[field] = (score, " ".join(words[n:]).lstrip(" :-–—"))

    if best:
        ordered = sorted(best.items(), key=lambda item: item[1][0], reverse=True)
        field, (score, content) = ordered[0]
        # If different fields are almost equally likely, leave unclassified.
        if len(ordered) == 1 or score - ordered[1][1][0] >= 0.035:
            return field, content
    return None, line


def _clean_date(text):
    # Zero in place of O is a common OCR substitution in October.
    return re.sub(r"\b0ct", "Oct", text, flags=re.I)


def extract_header(raw_text, record):
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    for i, line in enumerate(lines[:8]):
        if i < 4 and record["date"] is None:
            date = _DATE_RE.search(line)
            if date:
                record["date"] = _clean_date(date.group())

        if _EXPERIMENT_NUMBER.fullmatch(line) and i + 1 < len(lines):
            candidate = lines[i + 1]
            field, _ = detect_heading(candidate, fuzzy=False)
            if field is None and 2 <= len(candidate) <= 100 and len(candidate.split()) <= 12:
                if re.search(r"[A-Za-z]", candidate):
                    record["experiment_name"] = candidate

        quoted = re.match(
            r'^report\s+on\s+(?:a\s+)?laboratory\s+experiment\s*["“](.+?)["”]\s*$',
            line, re.I,
        )
        if quoted:
            record["experiment_name"] = quoted.group(1).strip()

        prefix, sep, suffix = line.partition(":")
        # Accept a recognizable lab-report label even when one word is noisy.
        tail = normalize_heading(" ".join(prefix.split()[-2:]))
        if sep and (
            re.search(r"\blab(?:oratory)?\s+report\s*$", prefix, re.I)
            or (
                prefix.lower().strip().endswith("report")
                and SequenceMatcher(None, tail, "labreport").ratio() >= 0.76
            )
        ):
            title = _DATE_RE.sub("", suffix).strip(" :-–—")
            if title:
                record["experiment_name"] = title


def add_content(record, field, content):
    content = content.strip()
    if not content:
        return
    if field == "equipment":
        record[field].extend(
            item.strip() for item in re.split(r"[,;]", content) if item.strip()
        )
    elif field == "method":
        step = _STEP.match(content)
        if step:
            record[field].append(step.group(1).strip())
        elif record[field]:
            record[field][-1] += " " + content
        else:
            record[field].append(content)
    elif isinstance(record[field], list):
        record[field].append(content)
    elif record[field] is None:
        record[field] = content
    else:
        record[field] += " " + content


def convert_value(value):
    """Convert only unambiguous numbers. Keep uncertain OCR as text."""
    if value is None:
        return None
    value = str(value).strip()
    if not value:
        return None
    if _NUMBER.fullmatch(value):
        try:
            if re.fullmatch(r"[+-]?\d+", value):
                return int(value)
            number = float(value)
            if math.isfinite(number):
                return number
        except (ValueError, OverflowError):
            pass
    return value


def extract_tables(raw_text):
    """Fallback for text that already contains explicit pipe delimiters."""
    tables = []
    current = None
    for line in raw_text.splitlines() + [""]:
        if "|" in line:
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if current is None:
                current = {"title": None, "columns": cells, "rows": []}
            elif len(cells) == len(current["columns"]):
                current["rows"].append([convert_value(cell) for cell in cells])
        else:
            if current is not None and len(current["columns"]) >= 2 and current["rows"]:
                tables.append(current)
            current = None
    return tables


def _extract_sections(lines, excluded=None):
    record = create_empty_record()
    section = None
    excluded = excluded or set()
    for i, raw in enumerate(lines):
        if i in excluded:
            section = None
            continue
        line = raw.strip()
        if not line:
            continue
        if "|" in line:
            section = None
            continue

        field, content = detect_heading(line)
        if field in ("tables", "_ignore", "_experiment_number"):
            section = None
            continue
        if field in record and field != "tables":
            section = field
            if content:
                add_content(record, field, content)
        elif section:
            add_content(record, section, line)

        # Metadata headings are single-line fields, not prose sections.
        if section in ("date", "experiment_name") and record[section] is not None:
            section = None

    extract_header("\n".join(lines), record)
    return record


def extract_fields(raw_text):
    if not raw_text or not raw_text.strip():
        return create_empty_record()
    record = _extract_sections(raw_text.splitlines())
    record["tables"] = extract_tables(raw_text)
    return record


# ---- OCR geometry --------------------------------------------------------

def _bounds(block):
    box = block["bbox"]
    if len(box) == 4 and all(isinstance(x, (int, float)) for x in box):
        return tuple(box)
    xs = [point[0] for point in box]
    ys = [point[1] for point in box]
    return min(xs), min(ys), max(xs), max(ys)


def get_x_center(block):
    left, _, right, _ = _bounds(block)
    return (left + right) / 2


def _x(block, mode):
    return _bounds(block)[0] if mode == "left" else get_x_center(block)


def _y(block):
    _, top, _, bottom = _bounds(block)
    return (top + bottom) / 2


def group_ocr_rows(blocks):
    """Reuse OCR row indices; fall back to y geometry if indices are absent."""
    valid = []
    for block in blocks:
        if not str(block.get("text") or "").strip():
            continue
        try:
            _bounds(block)
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        valid.append(block)
    if not valid:
        return []

    if all(isinstance(b.get("row_index"), int) for b in valid):
        rows = {}
        for block in valid:
            rows.setdefault(block["row_index"], []).append(block)
        return [sorted(rows[i], key=get_x_center) for i in sorted(rows)]

    heights = [max(1, _bounds(b)[3] - _bounds(b)[1]) for b in valid]
    tolerance = max(2, median(heights) * 0.55)
    rows = []
    for block in sorted(valid, key=_y):
        if rows and abs(_y(block) - median(_y(b) for b in rows[-1])) <= tolerance:
            rows[-1].append(block)
        else:
            rows.append([block])
    return [sorted(row, key=get_x_center) for row in rows]


def _row_text(row):
    return " ".join(str(block["text"]).strip() for block in row)


def _numeric_like(text):
    text = str(text).strip()
    # A reading such as "0.25 A", "12.?" or "5 * 0.05" may have OCR noise.
    # Reject ordinary sentences, even if they begin with a step number.
    if len(text) > 32 or len(text.split()) > 6:
        return False
    if not _NUMERIC_START.match(text):
        return False
    return not re.search(r"[A-Za-z]{4,}", text)


def _data_row(row):
    numeric = sum(_numeric_like(b["text"]) for b in row)
    return numeric >= 2 and numeric / len(row) >= 0.5


def _tolerance(rows, width, mode):
    gaps = []
    for row in rows:
        positions = sorted(_x(b, mode) for b in row)
        gaps.extend(b - a for a, b in zip(positions, positions[1:]) if b > a)
    typical_gap = median(gaps) if gaps else width * 0.08
    # Adapt to actual column spacing instead of treating 4% of every page
    # as a universal cell-matching distance.
    return max(2.0, min(width * 0.045, typical_gap * 0.30))


def _anchors(rows, width, mode):
    tolerance = _tolerance(rows, width, mode)
    observations = sorted(
        (_x(block, mode), i)
        for i, row in enumerate(rows)
        for block in row
    )
    clusters = []
    for x, row_id in observations:
        if clusters and abs(x - median(p[0] for p in clusters[-1])) <= tolerance:
            clusters[-1].append((x, row_id))
        else:
            clusters.append([(x, row_id)])
    # A column must be visible in at least two distinct rows.
    return [
        median(p[0] for p in cluster)
        for cluster in clusters
        if len({p[1] for p in cluster}) >= 2
    ]


def _align(row, anchors, mode, tolerance, header=False):
    cells = [None] * len(anchors)
    matched = 0
    if len(anchors) < 2:
        return cells, matched
    for block in row:
        x = _x(block, mode)
        index = min(range(len(anchors)), key=lambda i: abs(anchors[i] - x))
        gaps = []
        if index:
            gaps.append(anchors[index] - anchors[index - 1])
        if index + 1 < len(anchors):
            gaps.append(anchors[index + 1] - anchors[index])
        limit = min(gaps) * 0.48 if gaps else tolerance
        if not header:
            limit = min(limit, tolerance * 1.65)
        if abs(anchors[index] - x) > max(2.0, limit):
            continue
        text = str(block["text"]).strip()
        cells[index] = text if cells[index] is None else cells[index] + " " + text
        matched += 1
    return cells, matched


def _column_model(rows, width):
    models = []
    for mode in ("center", "left"):
        anchors = _anchors(rows, width, mode)
        if len(anchors) < 2:
            continue
        tolerance = _tolerance(rows, width, mode)
        aligned = [_align(row, anchors, mode, tolerance) for row in rows]
        coverage = sum(matched for _, matched in aligned)
        occupied = sum(sum(cell is not None for cell in cells) for cells, _ in aligned)
        good_rows = sum(sum(cell is not None for cell in cells) >= 2 for cells, _ in aligned)
        if good_rows >= 2:
            # Favor consistent alignment; penalize collisions and needless columns.
            models.append(((good_rows, occupied, coverage, -len(anchors)), anchors, mode, tolerance))
    return max(models, key=lambda m: m[0])[1:] if models else None


def detect_columns(rows, image_width):
    # Public helper retained for existing external callers (center coordinates).
    return _anchors(rows, image_width, "center")


def align_row(row, columns, image_width):
    return _align(
        row, columns, "center", _tolerance([row], image_width, "center")
    )[0]


def _compatible(a, b, width):
    """Require at least two shared positions in neighboring candidate rows."""
    for mode in ("center", "left"):
        tolerance = _tolerance([a, b], width, mode) * 1.5
        left = sorted(_x(block, mode) for block in a)
        right = sorted(_x(block, mode) for block in b)
        i = j = matched = 0
        while i < len(left) and j < len(right):
            if abs(left[i] - right[j]) <= tolerance:
                matched += 1
                i += 1
                j += 1
            elif left[i] < right[j]:
                i += 1
            else:
                j += 1
        if matched >= 2:
            return True
    return False


def _caption(row):
    text = _row_text(row)
    field, _ = detect_heading(text)
    # Caption-only headings or explicit "Table <number>..." descriptions.
    first = normalize_heading(text.split()[0]) if text.split() else ""
    if field == "tables" and (
        len(text.split()) <= 3
        or SequenceMatcher(None, first, "table").ratio() >= 0.80
        or re.match(r"^(?:observation|data)\s+table\b", text, re.I)
    ):
        return text
    return None


def _boundary(row):
    if _data_row(row):
        return False
    if _caption(row):
        return True
    field, _ = detect_heading(_row_text(row))
    return field is not None


def _obvious_header(row):
    # Do not bridge two numeric groups across a new, clearly textual header.
    labels = sum(
        bool(re.search(r"[A-Za-z]{3,}|\([A-Za-z]{1,5}\)", str(b["text"])))
        for b in row
    )
    return labels >= 2 and not _data_row(row)


def _table_runs(rows, width):
    """Find numeric row runs without requiring any recognized heading."""
    candidates = [i for i, row in enumerate(rows) if _data_row(row)]
    if not candidates:
        return []
    runs = []
    current = [candidates[0]]
    for index in candidates[1:]:
        previous = current[-1]
        between = rows[previous + 1:index]
        if (
            index - previous <= 2
            and not any(_boundary(row) or _obvious_header(row) for row in between)
            and _compatible(rows[previous], rows[index], width)
            and all(
                len(row) >= 2 and _compatible(rows[previous], row, width)
                for row in between
            )
        ):
            current.append(index)
        else:
            if len(current) >= 2:
                runs.append(current)
            current = [index]
    if len(current) >= 2:
        runs.append(current)
    return runs


def _header_like(row, anchors, mode, tolerance):
    if len(row) < 2 or _boundary(row) or _data_row(row):
        return None
    text = _row_text(row)
    # Short labels are acceptable; long prose is not a column heading.
    if len(text.split()) > max(14, len(anchors) * 6):
        return None
    if not re.search(r"[A-Za-z]", text):
        return None
    cells, matched = _align(row, anchors, mode, tolerance, header=True)
    if sum(cell is not None for cell in cells) < 2 or matched < len(row) * 0.6:
        return None
    return cells


def _extract_layout_tables_v2(rows, width):
    entries = []
    used = set()
    for run in _table_runs(rows, width):
        start, end = run[0], run[-1]
        data_indices = list(range(start, end + 1))
        model = _column_model([rows[i] for i in data_indices], width)
        if model is None:
            continue
        anchors, mode, tolerance = model
        aligned = []
        for i in data_indices:
            cells, matched = _align(rows[i], anchors, mode, tolerance)
            if sum(cell is not None for cell in cells) >= 2:
                aligned.append((i, [convert_value(cell) for cell in cells]))
        if len(aligned) < 2:
            continue

        # Capture neighboring header lines when supported by the same columns.
        header_rows = []
        cursor = start - 1
        while cursor >= 0 and cursor not in used and len(header_rows) < 3:
            header = _header_like(rows[cursor], anchors, mode, tolerance)
            if header is None:
                break
            header_rows.insert(0, (cursor, header))
            cursor -= 1

        headers = []
        for col in range(len(anchors)):
            fragments = [cells[col] for _, cells in header_rows if cells[col]]
            headers.append(" ".join(fragments) if fragments else f"Column {col + 1}")

        title = None
        # A caption may be separated from the data by several header lines.
        # Do not cross a recognized section or earlier table.
        for j in range(cursor, max(-1, cursor - 8), -1):
            if j in used:
                break
            title = _caption(rows[j])
            if title:
                used.add(j)
                break
            if _boundary(rows[j]) or _data_row(rows[j]):
                break
        used.update(i for i, _ in header_rows)
        used.update(i for i, _ in aligned)
        entries.append((start, {
            "title": title,
            "columns": headers,
            "rows": [cells for _, cells in aligned],
        }))

    # Caption-assisted fallback: some old OCR outputs contain so many
    # damaged digits that no numeric run survives. A recognized caption and
    # repeated positions can still support a table. Never use a caption alone.
    # Skip caption regions already represented by a layout-first table.
    for i, row in enumerate(rows):
        title = _caption(row)
        if not title or i in used:
            continue
        region = []
        for j in range(i + 1, len(rows)):
            if j in used or _boundary(rows[j]):
                break
            region.append(j)
        if any(j in used for j in range(i, (region[-1] + 2) if region else i + 1)):
            continue
        candidates = [j for j in region if len(rows[j]) >= 2]
        if len(candidates) < 3:
            continue
        model = _column_model([rows[j] for j in candidates], width)
        if model is None:
            continue
        anchors, mode, tolerance = model
        aligned = []
        for j in candidates:
            cells, matched = _align(rows[j], anchors, mode, tolerance, header=True)
            if sum(cell is not None for cell in cells) >= 2 and matched >= len(rows[j]) * 0.6:
                aligned.append((j, cells))
        if len(aligned) < 3:
            continue

        first_index, first_cells = aligned[0]
        has_header = _header_like(rows[first_index], anchors, mode, tolerance) is not None
        headers = (
            [cell or f"Column {k + 1}" for k, cell in enumerate(first_cells)]
            if has_header else [f"Column {k + 1}" for k in range(len(anchors))]
        )
        data = aligned[1:] if has_header else aligned
        used.add(i)
        used.update(j for j, _ in aligned)
        entries.append((first_index, {
            "title": title,
            "columns": headers,
            "rows": [[convert_value(cell) for cell in cells] for _, cells in data],
        }))

    return [table for _, table in sorted(entries, key=lambda item: item[0])], used


# ---- regular numeric tables with explicit column-label evidence -----------

# Only recognize a complete scalar with an optional known measurement unit.
# Units are retained in the header/audit text; no rescaling or guessing.
_MEASURE = re.compile(
    r"^([+\-−]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?)"
    r"\s*(mm|cm|km|nm|µm|μm|m|ms|µs|μs|s|min|h|"
    r"Hz|kHz|MHz|mV|V|µA|μA|mA|A|kΩ|MΩ|Ω|"
    r"mg|kg|g|N|J|W|kPa|Pa|K|°C|°F|°|%)?$"
)

def _measurement(text):
    match = _MEASURE.fullmatch(str(text).strip())
    if match is None:
        return None
    value = convert_value(match.group(1).replace("−", "-"))
    if not isinstance(value, (int, float)):
        return None
    return value, match.group(2)


def _merge_header_fragments(row):
    """Combine vertically stacked textual pieces of the same header cell."""
    merged = []
    for block in sorted(row, key=get_x_center):
        if merged and _measurement(block["text"]) is None and _measurement(merged[-1]["text"]) is None:
            prev = merged[-1]
            x1, y1, x2, y2 = _bounds(prev)
            a1, b1, a2, b2 = _bounds(block)
            overlap = max(0, min(x2, a2) - max(x1, a1))
            min_width = max(1, min(x2 - x1, a2 - a1))
            min_height = max(1, min(y2 - y1, b2 - b1))
            if overlap >= 0.65 * min_width and abs(_y(prev) - _y(block)) >= 0.45 * min_height:
                parts = sorted([prev, block], key=_y)
                left, top = min(x1, a1), min(y1, b1)
                right, bottom = max(x2, a2), max(y2, b2)
                merged[-1] = dict(
                    prev,
                    text=" ".join(str(p["text"]).strip() for p in parts),
                    bbox=[[left, top], [right, top], [right, bottom], [left, bottom]],
                )
                continue
        merged.append(block)
    return merged


def _regular_grid_header(row):
    """Numeric labels like 10°, 20° can be headers, not data readings.

    Require a textual axis label plus several *explicitly unit-labelled*
    numeric column labels. The special path is deliberately narrow: ordinary
    tables continue through the existing layout-first extraction.
    """
    if len(row) < 4:
        return False
    first = str(row[0]["text"]).strip()
    if not re.search(r"[A-Za-z]{3,}", first) or _measurement(first):
        return False
    labels = [_measurement(b["text"]) for b in row[1:]]
    return (
        sum(m is not None and m[1] is not None for m in labels) >= max(3, len(labels) - 1)
        and all(m is not None for m in labels)
    )


def _row_profile(row):
    xs = [get_x_center(b) for b in row]
    if len(xs) < 2 or xs[-1] <= xs[0]:
        return None
    span = xs[-1] - xs[0]
    return xs, span, (xs[0] + xs[-1]) / 2, [(x - xs[0]) / span for x in xs]


def _profile_matches(row, reference):
    """Match column order after allowing for horizontal scale/translation."""
    candidate = _row_profile(row)
    target = _row_profile(reference)
    if candidate is None or target is None or len(row) != len(reference):
        return False
    _, span, mid, p = candidate
    _, ref_span, ref_mid, q = target
    if not 0.70 <= span / ref_span <= 1.35:
        return False
    if abs(mid - ref_mid) > ref_span * 0.12:
        return False
    # Compare relative rather than absolute positions, to tolerate skew and
    # perspective without treating a shifted cell as a new column.
    gap = median(b - a for a, b in zip(q, q[1:]))
    return gap > 0 and max(abs(a - b) for a, b in zip(p, q)) <= gap * 0.46


def _regular_values(row, reference):
    """Return numeric blocks, rejecting prose and internal nonnumeric cells."""
    values = [b for b in row if _measurement(b["text"]) is not None]
    extras = [b for b in row if _measurement(b["text"]) is None]
    if extras:
        positions = [get_x_center(b) for b in reference]
        spacing = median(b-a for a,b in zip(positions, positions[1:]))
        if spacing <= 0:
            return None
        for b in extras:
            # Isolated, border-like glyphs may be ignored only beyond the
            # outer grid, never in a measurement cell.
            if str(b["text"]).strip() not in {"I", "l", "|", "│", "┃"}:
                return None
            x = get_x_center(b)
            if (
                positions[0] - spacing * 0.55
                <= x
                <= positions[-1] + spacing * 0.55
            ):
                return None
    return sorted(values, key=get_x_center)


def _fragment_is_near(a, b):
    if not a or not b:
        return False
    heights = [
        max(1, _bounds(block)[3] - _bounds(block)[1])
        for block in a + b
    ]
    return abs(median(_y(block) for block in a) - median(_y(block) for block in b)) <= (
        1.35 * median(heights)
    )


def _unit_aware_column(header, measurements, original):
    """Keep units explicit and convert only consistent column readings."""
    units = {m[1] for m in measurements if m[1]}
    if len(units) > 1:
        # Mixed scales/units would require a separate conversion policy.
        return header, [convert_value(s) for s in original]
    if not units:
        return header, [m[0] for m in measurements]
    unit = next(iter(units))
    # A header containing a competing measurement unit is ambiguous.
    # Do not remove units in that case.
    unit_hints = re.findall(r"\(([^()]+)\)|\[([^\[\]]+)\]", header)
    hints = {a or b for a, b in unit_hints}
    if hints and unit not in hints:
        return header, [convert_value(s) for s in original]
    unit_in_header = (
        unit in hints
        or re.search(r"(?<![A-Za-z0-9])" + re.escape(unit) + r"$", header)
    )
    if not unit_in_header:
        # Require repeated agreement, not a one-off suffix on an OCR block.
        # Bare readings are ambiguous unless a unit was already established.
        if sum(m[1] == unit for m in measurements) < 2 or any(m[1] is None for m in measurements):
            return header, [convert_value(s) for s in original]
        if _measurement(header) is not None:
            # A numeric label with units describes the independent variable,
            # not necessarily the unit of the cells beneath it.
            return header, [convert_value(s) for s in original]
        header = f"{header} ({unit})"
    return header, [m[0] for m in measurements]


def _read_regular_grid(rows, start):
    """Identify a table with stable ordinal columns and an explicit header.

    Returns a candidate only with at least four full rows and no unresolved
    adjacent numeric readings. All predicted measurements originate in OCR.
    """
    header = _merge_header_fragments(rows[start])
    if not _regular_grid_header(header):
        return None
    count = len(header)
    reference = header
    data = []
    used = {start}
    i = start + 1

    while i < len(rows):
        # A second explicit header marks a separate table.
        if _regular_grid_header(rows[i]):
            break
        values = _regular_values(rows[i], reference)
        complete = values is not None and len(values) == count and _profile_matches(values, reference)
        if complete:
            data.append(values)
            used.add(i)
            # Keep a fixed measurement-row reference after the first match.
            # This avoids accumulating small position drift over many rows.
            if len(data) == 1:
                reference = values
            i += 1
            continue

        # OCR sometimes divides a tilted row at its final or initial cell.
        # Join two fragments only with strong y and ordinal-x evidence.
        if values and 0 < len(values) < count and i + 1 < len(rows):
            following = _regular_values(rows[i + 1], reference)
            if following and min(len(values), len(following)) <= 2 and len(values) + len(following) == count:
                joined = sorted(values + following, key=get_x_center)
                if _fragment_is_near(values, following) and _profile_matches(joined, reference):
                    data.append(joined)
                    used.update((i, i + 1))
                    if len(data) == 1:
                        reference = joined
                    i += 2
                    continue

        # Do not replace the legacy extractor if we stopped at what is
        # probably another data row in the same table.
        if values and len(values) >= 2:
            span = get_x_center(values[-1]) - get_x_center(values[0])
            ref_span = get_x_center(reference[-1]) - get_x_center(reference[0])
            if span >= ref_span * 0.35:
                return None
        if _data_row(rows[i]):
            return None
        break

    if len(data) < 4:
        return None
    columns = [str(b["text"]).strip() for b in header]
    converted = [[] for _ in data]
    for col in range(count):
        original = [str(row[col]["text"]).strip() for row in data]
        measurements = [_measurement(text) for text in original]
        columns[col], values = _unit_aware_column(columns[col], measurements, original)
        for r, value in enumerate(values):
            converted[r].append(value)

    title = _caption(rows[start - 1]) if start else None
    if title:
        used.add(start - 1)
    return {
        "title": title,
        "columns": columns,
        "rows": converted,
    }, used, i


def _extract_layout_tables_v4(rows, width):
    # A strong numeric-label header provides evidence for a fixed table width.
    # Process only this verified region with the ordinal method, leaving the
    # prior extraction algorithm unchanged on other regions of the page.
    candidates = []
    cursor = 0
    while cursor < len(rows):
        result = _read_regular_grid(rows, cursor)
        if result is None:
            cursor += 1
            continue
        table, used, end = result
        first = min(used)
        candidates.append((first, end, table, used))
        cursor = end
    if not candidates:
        return _extract_layout_tables_v2(rows, width)

    tables = []
    used = set()
    cursor = 0
    for first, end, table, grid_used in candidates:
        if first < cursor:
            continue
        before, before_used = _extract_layout_tables_v2(rows[cursor:first], width)
        tables.extend(before)
        used.update(cursor + j for j in before_used)
        tables.append(table)
        used.update(grid_used)
        cursor = end
    remaining, remaining_used = _extract_layout_tables_v2(rows[cursor:], width)
    tables.extend(remaining)
    used.update(cursor + j for j in remaining_used)
    return tables, used


# ---- separately captioned side-by-side tables ----------------------------

def _table_caption_block(block):
    text = str(block["text"]).strip()
    return bool(re.match(r"^Table\s*\d+(?:[.\-]\d+)*\s*[:.\-–—]?", text, re.I))


def _caption_spacing(text):
    """Normalize whitespace around a caption separator and resistance unit."""
    text = re.sub(r"\s*:\s*", ": ", text.strip())
    text = re.sub(r"(?<=\d)\s*Ω", " Ω", text)
    return re.sub(r"Ω(?=[A-Za-z])", "Ω ", text)


def _unit_token(text):
    parsed = _measurement("1 " + str(text).strip())
    return parsed[1] if parsed is not None else None


def _parallel_headers(header_rows, anchors):
    """Reconstruct spanning labels over observed unit subcolumns.

    A parent label centered between two unit cells may describe both cells.
    Do not copy a missing unit from a neighboring table.
    """
    units = {}
    labels = []
    gap = median(b - a for a, b in zip(anchors, anchors[1:]))
    for row in header_rows:
        for block in row:
            text = str(block["text"]).strip()
            x = get_x_center(block)
            unit = _unit_token(text)
            index = min(range(len(anchors)), key=lambda i: abs(anchors[i] - x))
            if unit and abs(anchors[index] - x) <= gap * 0.45:
                units[index] = unit
            elif text:
                labels.append((x, text))
    if not labels:
        return [units.get(i, f"Column {i + 1}") for i in range(len(anchors))]

    headers = []
    for i, x in enumerate(anchors):
        center, label = min(labels, key=lambda item: abs(item[0] - x))
        limit = gap * (0.75 if i in units else 0.46)
        if abs(center - x) > limit:
            label = ""
        unit = units.get(i)
        if label and unit:
            if not re.search(r"(?:\(|\s)" + re.escape(unit) + r"\)?$", label):
                label = f"{label} ({unit})"
        elif unit:
            label = unit
        headers.append(label or f"Column {i + 1}")
    return headers


def _read_parallel_tables(rows, start, width):
    captions = rows[start]
    if len(captions) < 2 or not all(_table_caption_block(b) for b in captions):
        return None
    captions = sorted(captions, key=get_x_center)
    centers = [get_x_center(b) for b in captions]
    if any(b - a < width * 0.10 for a, b in zip(centers, centers[1:])):
        return None
    if any(_bounds(a)[2] > _bounds(b)[0] for a, b in zip(captions, captions[1:])):
        return None
    boundaries = [(a + b) / 2 for a, b in zip(centers, centers[1:])]

    def partition(row):
        panels = [[] for _ in captions]
        for block in row:
            i = sum(get_x_center(block) > boundary for boundary in boundaries)
            panels[i].append(block)
        return panels

    def complete_panel(panel):
        # This high-precision path applies only to well-read numerical panels.
        return len(panel) >= 2 and all(_measurement(b["text"]) is not None for b in panel)

    data_start = None
    headers = []
    for j in range(start + 1, min(len(rows), start + 6)):
        panels = partition(rows[j])
        if all(complete_panel(panel) for panel in panels):
            data_start = j
            break
        if any(_table_caption_block(b) for b in rows[j]) or all(_data_row(p) for p in panels if p):
            return None
        headers.append(panels)
    if data_start is None or not headers:
        return None

    first = partition(rows[data_start])
    counts = [len(panel) for panel in first]
    groups = [[] for _ in captions]
    end = data_start
    while end < len(rows):
        panels = partition(rows[end])
        valid = [
            len(panel) == count and complete_panel(panel) and _profile_matches(panel, reference)
            for panel, count, reference in zip(panels, counts, first)
        ]
        if not all(valid):
            # If even one panel appears to continue, the page has uneven or
            # incomplete panels. Preserve the old fallback in that case.
            if any(complete_panel(panel) and _compatible(panel, ref, width) for panel, ref in zip(panels, first)):
                return None
            break
        for group, panel in zip(groups, panels):
            group.append(panel)
        end += 1
    if end - data_start < 3:
        return None

    tables = []
    for index, group in enumerate(groups):
        anchors = [median(get_x_center(row[col]) for row in group) for col in range(counts[index])]
        columns = _parallel_headers([row[index] for row in headers], anchors)
        converted = [[] for _ in group]
        for col in range(counts[index]):
            original = [str(row[col]["text"]).strip() for row in group]
            values = [_measurement(text) for text in original]
            columns[col], numbers = _unit_aware_column(columns[col], values, original)
            for i, number in enumerate(numbers):
                converted[i].append(number)
        tables.append({
            "title": _caption_spacing(str(captions[index]["text"])),
            "columns": columns,
            "rows": converted,
        })
    return tables, set(range(start, end)), end


# ---- nominal/measured/error summary tables -------------------------------

def _summary_nominal(text):
    # A nominal label may be a scalar with a unit and an object description.
    # Preserve the description; normalize only the spacing around the unit.
    text = str(text).strip()
    match = re.match(r"^([+\-]?\d+(?:\.\d+)?)\s*(Ω|kΩ|MΩ|mm|cm|mV|mA|V|A|kg|g|m|s)\s*([A-Za-z].*)$", text)
    if match:
        return f"{match.group(1)} {match.group(2)} {match.group(3).strip()}"
    return None


def _summary_row(row):
    # Accept only a clear label, a measurable scalar (or an explicit
    # equality with that scalar on the right), and an error reading.
    if len(row) not in (3, 4):
        return None
    nominal = _summary_nominal(row[0]["text"])
    if nominal is None:
        return None
    expression = str(row[1]["text"]).strip()
    rhs = expression.rsplit("=", 1)[-1].strip()
    measured = _measurement(rhs)
    if measured is None:
        return None
    value, unit = measured
    if len(row) == 4:
        separate_unit = _unit_token(row[2]["text"])
        if separate_unit is None or (unit and unit != separate_unit):
            return None
        unit = separate_unit
    error_text = str(row[-1]["text"]).strip()
    error = _measurement(error_text)
    if error is not None and error[1] in (None, "%"):
        error_value = error[0]
    elif "%" in error_text and _NUMERIC_START.match(error_text):
        # Keep malformed OCR, rather than deleting a possible digit.
        error_value = error_text
    else:
        return None
    return nominal, value, unit, error_value


def _read_summary_table(rows, start):
    initial = _row_text(rows[start]).casefold()
    if "nominal" not in initial or not ("error" in initial or "%" in initial):
        return None

    header = []
    data_start = None
    for j in range(start, min(len(rows), start + 6)):
        if _summary_row(rows[j]) is not None:
            data_start = j
            break
        if j != start and any(_table_caption_block(b) for b in rows[j]):
            return None
        header.append(_row_text(rows[j]))
    if data_start is None or "measured" not in " ".join(header).casefold():
        return None

    parsed = []
    end = data_start
    while end < len(rows):
        candidate = _summary_row(rows[end])
        if candidate is None:
            break
        parsed.append(candidate)
        end += 1
    if len(parsed) < 2:
        return None
    # Confirm repeated positions for the three conceptual cells.
    first = rows[data_start]
    for row in rows[data_start + 1:end]:
        if abs(get_x_center(first[0]) - get_x_center(row[0])) > max(3, (_bounds(first[0])[2] - _bounds(first[0])[0]) * 0.5):
            return None
    units = {unit for _, _, unit, _ in parsed if unit}
    if len(units) > 1:
        return None
    unit = next(iter(units), None)
    if unit and any(item[2] is None for item in parsed):
        return None

    # Canonical semantic labels: each is supported by the observed header
    # words. The measured unit is supported by repeated OCR unit tokens.
    measured_header = f"Measured value ({unit})" if unit else "Measured value"
    table = {
        "title": None,
        "columns": ["Nominal value", measured_header, "% Error"],
        "rows": [[nominal, value, error] for nominal, value, _, error in parsed],
    }
    return [table], set(range(start, end)), end


# ---- wrapped observation equations and hierarchical headers --------------

# Recognize a visibly incomplete arithmetic cell. Never evaluate it:
# its continuation must be an actual OCR block in the same column.
_EQUATION_PREFIX = re.compile(
    r"^[+\-]?(?:\d+(?:\.\d*)?|\.\d+)"
    r"(?:\s*[×÷*/+−\-]\s*[+\-]?(?:\d+(?:\.\d*)?|\.\d+))+\s*=$"
)


def _scalar_reading(text):
    value = str(text).strip()
    if value.startswith("="):
        value = value[1:].strip()
    return _measurement(value)


def _observed_equation(prefix, result):
    # Whitespace normalization only: do not compute, round, or replace digits.
    prefix = str(prefix).strip()[:-1].strip()
    prefix = re.sub(r"\s*([×÷*/+−])\s*", r" \1 ", prefix)
    match = _MEASURE.fullmatch(str(result).strip())
    if not match:
        return None
    number, unit = match.groups()
    return f"{prefix} = {number}" + (f" {unit}" if unit else "")


def _wrapped_group(rows, start, reference):
    if start + 1 >= len(rows):
        return None
    row, continuation = rows[start], rows[start + 1]
    if len(row) != len(reference) or not _profile_matches(row, reference):
        return None
    anchors = [get_x_center(b) for b in reference]
    spacing = median(b-a for a,b in zip(anchors, anchors[1:]))
    unfinished = [
        i for i, b in enumerate(row)
        if _EQUATION_PREFIX.fullmatch(str(b["text"]).strip())
    ]
    if not unfinished or len(continuation) != len(unfinished):
        return None
    if not _fragment_is_near(row, continuation):
        return None
    completions = {}
    for b in continuation:
        i = min(unfinished, key=lambda j: abs(get_x_center(row[j]) - get_x_center(b)))
        if i in completions or abs(get_x_center(row[i]) - get_x_center(b)) > spacing * 0.35:
            return None
        if _measurement(b["text"]) is None:
            return None
        completions[i] = _observed_equation(row[i]["text"], b["text"])
    if any(value is None for value in completions.values()):
        return None
    values = []
    for i, b in enumerate(row):
        text = str(b["text"]).strip()
        if i in unfinished:
            values.append((completions[i], None, "expression"))
        else:
            parsed = _scalar_reading(text)
            if parsed is None:
                return None
            values.append((parsed[0], parsed[1], text))
    return values, tuple(unfinished)


def _fraction_header(blocks, spacing):
    """Recognize a visible numerator over denominator beside an equality."""
    equals = [b for b in blocks if re.fullmatch(r"=\s*[A-Za-z][A-Za-z0-9]*", str(b["text"]).strip())]
    tokens = [b for b in blocks if re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", str(b["text"]).strip())]
    if len(blocks) != 3 or len(equals) != 1 or len(tokens) != 2:
        return None
    top, bottom = sorted(tokens, key=_y)
    eq = equals[0]
    if (
        abs(get_x_center(top) - get_x_center(bottom)) > spacing * 0.25
        or get_x_center(eq) <= max(get_x_center(top), get_x_center(bottom))
        or not _y(top) < _y(eq) < _y(bottom)
    ):
        return None
    return f"{top['text'].strip()}/{bottom['text'].strip()} = {eq['text'].strip()[1:].strip()}"


def _header_spacing(text):
    return re.sub(r"(?<=[A-Za-z0-9])\(", " (", str(text).strip())


def _hierarchical_headers(header_rows, anchors):
    """Join parent headers to aligned subheadings using horizontal position."""
    if not header_rows:
        return [f"Column {i+1}" for i in range(len(anchors))]
    spacing = median(b-a for a,b in zip(anchors, anchors[1:]))
    bottom = header_rows[-1]
    upper = header_rows[:-1]
    leaves = {}
    for b in bottom:
        x = get_x_center(b)
        index = min(range(len(anchors)), key=lambda i: abs(anchors[i]-x))
        if abs(anchors[index]-x) <= spacing * 0.40:
            leaves[index] = str(b["text"]).strip()

    headers = []
    for i, x in enumerate(anchors):
        leaf = leaves.get(i)
        if leaf:
            parent = None
            parent_row = None
            for j, row in enumerate(upper):
                candidates = [
                    block for block in row
                    if re.search(r"[A-Za-z]{3,}", str(block["text"]))
                    and abs(get_x_center(block)-x) <= spacing * 0.80
                ]
                if candidates:
                    parent = min(candidates, key=lambda b: abs(get_x_center(b)-x))
                    parent_row = j
                    break
            parts = []
            if parent is not None:
                parts.append(str(parent["text"]).strip())
                px = get_x_center(parent)
                for row in upper[parent_row+1:]:
                    nearby = [
                        b for b in row
                        if abs(get_x_center(b)-px) <= spacing * 0.28
                    ]
                    if nearby:
                        parts.append(str(min(nearby, key=lambda b: abs(get_x_center(b)-px))["text"]).strip())
            parts.append(leaf)
            headers.append(_header_spacing(" ".join(parts)))
        else:
            blocks = []
            for row in upper:
                for b in row:
                    bx = get_x_center(b)
                    index = min(range(len(anchors)), key=lambda k: abs(anchors[k]-bx))
                    if index == i and abs(x-bx) <= spacing * 0.48:
                        blocks.append(b)
            formula = _fraction_header(blocks, spacing)
            headers.append(formula or _header_spacing(" ".join(str(b["text"]) for b in blocks)) or f"Column {i+1}")
    return headers


def _read_wrapped_equation_table(rows, start):
    reference = rows[start]
    if len(reference) < 3 or not any(_EQUATION_PREFIX.fullmatch(str(b["text"]).strip()) for b in reference):
        return None
    readings = []
    pattern = None
    end = start
    while end < len(rows):
        result = _wrapped_group(rows, end, reference)
        if result is None:
            if _data_row(rows[end]) and _compatible(rows[end], reference, max(get_x_center(reference[-1]), 1)):
                return None
            break
        values, positions = result
        if pattern is not None and positions != pattern:
            return None
        pattern = positions
        readings.append(values)
        end += 2
    if len(readings) < 3:
        return None

    anchors = [median(get_x_center(rows[j][i]) for j in range(start, end, 2)) for i in range(len(reference))]
    spacing = median(b-a for a,b in zip(anchors, anchors[1:]))
    header_rows = []
    cursor = start - 1
    while cursor >= 0 and len(header_rows) < 4:
        row = rows[cursor]
        text = _row_text(row)
        if _boundary(row) or _data_row(row):
            break
        if len(text.split()) > len(anchors)*6:
            break
        if len(row) == 1 and not re.fullmatch(r"[A-Za-z0-9=/%]+", text.strip()):
            break
        if not all(min(abs(get_x_center(b)-x) for x in anchors) <= spacing*0.80 for b in row):
            break
        header_rows.insert(0, row)
        cursor -= 1
    if not header_rows:
        return None

    columns = _hierarchical_headers(header_rows, anchors)
    converted = [[] for _ in readings]
    for col in range(len(reference)):
        vals = [row[col] for row in readings]
        if col in pattern:
            numbers = [v[0] for v in vals]
        else:
            # Consistent units associated with explicit scalar readings can
            # be represented numerically. Raw strings stay in OCR audit data.
            units = {v[1] for v in vals}
            numbers = [v[0] for v in vals] if len(units) == 1 else [v[2] for v in vals]
        for i, value in enumerate(numbers):
            converted[i].append(value)
    title = _caption(rows[cursor]) if cursor >= 0 else None
    first = cursor if title else cursor + 1
    return [{"title":title, "columns":columns,"rows":converted}], set(range(first,end)), end


def _extract_layout_tables(rows, width):
    """Dispatch only well-supported regions to specialized layout readers."""
    regions = []
    cursor = 0
    while cursor < len(rows):
        result = (_read_parallel_tables(rows, cursor, width)
                  or _read_summary_table(rows, cursor)
                  or _read_wrapped_equation_table(rows, cursor))
        if result is None:
            cursor += 1
            continue
        tables, used, end = result
        first = min(used)
        if regions and first < regions[-1][1]:
            cursor += 1
            continue
        regions.append((first, end, tables, used))
        cursor = end
    if not regions:
        return _extract_layout_tables_v4(rows, width)

    output = []
    used = set()
    cursor = 0
    for start, end, tables, local_used in regions:
        before, before_used = _extract_layout_tables_v4(rows[cursor:start], width)
        output.extend(before)
        used.update(cursor + j for j in before_used)
        output.extend(tables)
        used.update(local_used)
        cursor = end
    remaining, remaining_used = _extract_layout_tables_v4(rows[cursor:], width)
    output.extend(remaining)
    used.update(cursor + j for j in remaining_used)
    return output, used


def extract_spatial_tables(ocr_data):
    rows = group_ocr_rows(ocr_data.get("blocks") or [])
    size = ocr_data.get("image_size") or []
    width = size[1] if len(size) >= 2 else max(
        (_bounds(b)[2] for row in rows for b in row), default=1
    )
    tables, _ = _extract_layout_tables(rows, max(width, 1))
    return tables


def extract_from_ocr(ocr_data, include_ocr=False):
    """Preserve LabTrace's schema. Optionally retain all recognized text/boxes.

    include_ocr=True adds an OCR audit object; by default existing callers and
    evaluation receive the unchanged schema.
    """
    raw_text = ocr_data.get("full_text") or ""
    rows = group_ocr_rows(ocr_data.get("blocks") or [])
    if rows:
        size = ocr_data.get("image_size") or []
        width = size[1] if len(size) >= 2 else max(
            (_bounds(b)[2] for row in rows for b in row), default=1
        )
        tables, used = _extract_layout_tables(rows, max(width, 1))
        record = _extract_sections([_row_text(row) for row in rows], used)
        record["tables"] = tables or extract_tables(raw_text)
    else:
        record = extract_fields(raw_text)

    if include_ocr:
        record["ocr"] = {
            "full_text": raw_text or "\n".join(_row_text(row) for row in rows),
            "blocks": ocr_data.get("blocks") or [],
            "engine_name": ocr_data.get("engine_name"),
            "avg_confidence": ocr_data.get("avg_confidence"),
            "coordinate_space": ocr_data.get("coordinate_space"),
            "image_size": ocr_data.get("image_size"),
        }
    return record

import re
from difflib import SequenceMatcher
from src.schema import create_empty_record


HEADINGS = {
    "experiment_name": ["experiment name", "experiment", "title"],
    "date": ["date"],
    "_ignore": [
        "theory", "principle", "circuit diagram",
        "diagram", "experimental setup",
        "graph", "teacher signature"
    ],
    "aim": ["aim", "objective"],
    "equipment": ["equipment", "apparatus", "materials"],
    "method": ["method", "procedure"],
    "calculations": ["calculations", "calculation", "formula"],
    "result": ["result", "conclusion"],
    "precautions": ["precautions", "precaution"],
    "errors": ["errors", "sources of error"],
    "tables": ["observations", "observation", "results",
               "observation table", "data table", "data tables", "table"]
}


def normalize_heading(text):
    text = text.lower().replace("4", "a")
    return re.sub(r"[^a-z]", "", text)


def candidate_heading_prefix(line):
    return " ".join(line.split()[:3])
def detect_heading(line):
    words = line.split()

    best_field = None
    best_score = 0
    best_content = ""

    for field, aliases in HEADINGS.items():
        for alias in aliases:

            count = len(alias.split())

            if len(words) < count:
                continue

            candidate = " ".join(words[:count])

            score = SequenceMatcher(
                None,
                normalize_heading(candidate),
                normalize_heading(alias)
            ).ratio()

            if score > best_score:
                best_score = score
                best_field = field
                best_content = " ".join(
                    words[count:]
                ).lstrip(" :-")

        threshold = 0.80

    if len(words) == 1:
        threshold = 0.55

    elif ":" in candidate_heading_prefix(line):
        threshold = 0.60

    if best_score >= threshold:
        return best_field, best_content

    return None, line


def extract_header(raw_text, record):
    lines = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip()
    ]

    date_pattern = (
        r"\b\d{1,2}\s*"
        r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
        r"[a-z]*\b"
    )


    # Detect standalone titles after numbered experiment headings
    for i, line in enumerate(lines[:8]):
        if re.fullmatch(
            r"experiment\s*(?:no\.?)?\s*[:.\-]?\s*\d+",
            line,
            re.IGNORECASE
        ):
            if i + 1 < len(lines):
                candidate = lines[i + 1].strip()
                field, _ = detect_heading(candidate)

                if (
                    field is None
                    and 2 <= len(candidate) <= 100
                    and len(candidate.split()) <= 12
                    and re.search(r"[A-Za-z]", candidate)
                ):
                    record["experiment_name"] = candidate
                    break

    for line in lines[:3]:
        date_match = re.search(
            date_pattern, line, re.IGNORECASE
        )

        if date_match and record["date"] is None:
            record["date"] = date_match.group()

        title_match = re.match(
            r"^(?:(?:physics|chemistry|biology)\s+)?"
            r"lab(?:oratory)?\s+report\s*:\s*(.+)$",
            line,
            re.IGNORECASE
        )

        if title_match:
            title = title_match.group(1)
            title = re.sub(
                date_pattern, "", title,
                flags=re.IGNORECASE
            ).strip(" :-")

            if title:
                record["experiment_name"] = title
def extract_fields(raw_text):
    record = create_empty_record()

    if not raw_text or not raw_text.strip():
        return record

    current_section = None

    for line in raw_text.splitlines():

        line = line.strip()

        if not line:
            continue

        field, content = detect_heading(line)

        if field in ("tables", "_ignore"):
            current_section = None
            continue

        if field:
            current_section = field

            if content:
                add_content(record, field, content)

        elif current_section:
            add_content(record, current_section, line)

    extract_header(raw_text, record)
    record["tables"] = extract_tables(raw_text)
    return record


def add_content(record, field, content):
    content = content.strip()

    if not content:
        return

    # Split equipment into individual items
    if field == "equipment":
        items = re.split(r"[,;]", content)

        for item in items:
            item = item.strip()

            if item:
                record[field].append(item)

        return

    # Group procedure lines into numbered steps
    if field == "method":
        step = re.match(r"^\d+(?:\s*[.)_\-]\s*|\s+)([A-Za-z].*)$", content)

        if step:
            record[field].append(step.group(1).strip())

        elif record[field]:
            record[field][-1] += " " + content

        else:
            record[field].append(content)

        return

    # Handle other list fields
    if isinstance(record[field], list):
        record[field].append(content)

    # Handle scalar fields
    elif record[field] is None:
        record[field] = content

    else:
        record[field] += " " + content

def convert_value(value):
    value = value.strip()

    if not value:
        return None

    try:
        return int(value)
    except ValueError:
        pass

    try:
        return float(value)
    except ValueError:
        return value


def extract_tables(raw_text):
    tables = []
    current_table = None

    for line in raw_text.splitlines():
        line = line.strip()

        if "|" in line:
            cells = [
                cell.strip()
                for cell in line.strip("|").split("|")
            ]

            if current_table is None:
                current_table = {
                    "title": None,
                    "columns": cells,
                    "rows": []
                }

            elif len(cells) == len(current_table["columns"]):
                current_table["rows"].append(
                    [convert_value(cell) for cell in cells]
                )

        else:
            if current_table is not None:
                tables.append(current_table)
                current_table = None

    if current_table is not None:
        tables.append(current_table)

    return tables
def get_x_center(block):
    return sum(point[0] for point in block["bbox"]) / 4


def group_ocr_rows(blocks):
    rows = {}

    for block in blocks:
        row_index = block["row_index"]
        rows.setdefault(row_index, []).append(block)

    return [
        sorted(rows[index], key=get_x_center)
        for index in sorted(rows)
    ]


def detect_columns(rows, image_width):
    tolerance = image_width * 0.04
    clusters = []

    positions = sorted(
        get_x_center(block)
        for row in rows
        for block in row
    )

    for x in positions:
        if not clusters:
            clusters.append([x])
            continue

        center = sum(clusters[-1]) / len(clusters[-1])

        if abs(x - center) <= tolerance:
            clusters[-1].append(x)
        else:
            clusters.append([x])

    return [
        sum(cluster) / len(cluster)
        for cluster in clusters
        if len(cluster) >= 2
    ]


def align_row(row, columns, image_width):
    cells = [None] * len(columns)
    tolerance = image_width * 0.04

    if not columns:
        return cells

    for block in row:
        x = get_x_center(block)

        index = min(
            range(len(columns)),
            key=lambda i: abs(columns[i] - x)
        )

        if abs(columns[index] - x) > tolerance:
            continue

        text = block["text"]

        if cells[index] is None:
            cells[index] = text
        else:
            cells[index] += " " + text

    return cells
def extract_spatial_tables(ocr_data):
    tables = []
    rows = group_ocr_rows(ocr_data["blocks"])
    image_width = ocr_data["image_size"][1]

    current_rows = []
    current_title = None
    inside_table = False

    def save_table():
        if len(current_rows) < 2:
            return

        columns = detect_columns(current_rows, image_width)

        if len(columns) < 2:
            return

        aligned = [
            align_row(row, columns, image_width)
            for row in current_rows
        ]

        aligned = [
            row for row in aligned
            if any(cell is not None for cell in row)
        ]

        if len(aligned) < 2:
            return

        headers = [
            cell if cell is not None else f"Column {i + 1}"
            for i, cell in enumerate(aligned[0])
        ]

        tables.append({
            "title": current_title,
            "columns": headers,
            "rows": [
                [
                    convert_value(cell)
                    if cell is not None else None
                    for cell in row
                ]
                for row in aligned[1:]
            ]
        })

    for row in rows:
        text = " ".join(block["text"] for block in row)

        field, content = detect_heading(text)

        if field == "tables":
            if inside_table:
                save_table()

            current_rows = []
            current_title = text
            inside_table = True
            continue

        if field is not None:
            if inside_table:
                save_table()

            current_rows = []
            inside_table = False
            continue

        if inside_table:
            current_rows.append(row)

    if inside_table:
        save_table()

    return tables
def extract_from_ocr(ocr_data):
    record = extract_fields(ocr_data["full_text"])

    spatial_tables = extract_spatial_tables(ocr_data)

    if spatial_tables:
        record["tables"] = spatial_tables

    return record
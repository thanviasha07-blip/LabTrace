import re
from src.schema import create_empty_record


def extract_fields(raw_text):
    record = create_empty_record()

    if not raw_text or not raw_text.strip():
        return record

    lines = raw_text.splitlines()

    section_patterns = {
        "experiment_name": r"^(experiment(?: name)?|title)\s*[:\-]\s*(.*)$",
        "date": r"^date\s*[:\-]\s*(.*)$",
        "aim": r"^(aim|objective)\s*[:\-]?\s*(.*)$",
        "equipment": r"^(equipment|apparatus|materials)\s*[:\-]?\s*(.*)$",
        "method": r"^(method|procedure)\s*[:\-]?\s*(.*)$",
        "calculations": r"^(calculations?|formula)\s*[:\-]?\s*(.*)$",
        "result": r"^(result|conclusion)\s*[:\-]?\s*(.*)$",
        "precautions": r"^precautions?\s*[:\-]?\s*(.*)$",
        "errors": r"^(errors?|sources of error)\s*[:\-]?\s*(.*)$"
    }

    current_section = None

    for line in lines:
        line = line.strip()

        if not line:
            continue

        if re.match(
            r"^(observations?|results|observation table|table\b)",
            line,
            re.IGNORECASE
        ):
            current_section = None
            continue

        matched = False

        for field, pattern in section_patterns.items():
            match = re.match(pattern, line, re.IGNORECASE)

            if match:
                current_section = field
                content = match.groups()[-1].strip()

                if content:
                    add_content(record, field, content)

                matched = True
                break

        if not matched and current_section:
            add_content(record, current_section, line)

        record["tables"] = extract_tables(raw_text)
        return record


def add_content(record, field, content):
    if isinstance(record[field], list):
        record[field].append(content)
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

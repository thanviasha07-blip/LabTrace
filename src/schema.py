def create_empty_record():
    return {
        "experiment_name": None,
        "date": None,
        "aim": None,
        "equipment": [],
        "method": [],
        "tables": [],
        "calculations": [],
        "result": None,
        "precautions": [],
        "errors": []
    }


def create_empty_table():
    return {
        "title": None,
        "columns": [],
        "rows": []
    }
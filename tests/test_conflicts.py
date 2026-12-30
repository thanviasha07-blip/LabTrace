import copy
import unittest

from src.conflicts import detect_conflicts


def table(columns, rows, title="Results"):
    return {"title": title, "columns": columns, "rows": rows}


def record(*tables, **fields):
    return {"tables": list(tables), **fields}


def types(report):
    return [c["type"] for c in report["conflicts"]]


class ConflictTests(unittest.TestCase):
    def test_equal_decimal_not_conflict(self):
        left = record(table(["L (cm)", "T (s)"], [[20, .9]]))
        right = record(table(["L (cm)", "T (s)"], [["20.0cm", "0.90 s"]]))
        r = detect_conflicts(left, right)
        self.assertEqual(r["status"], "AGREEMENT")
        self.assertEqual(r["summary"]["matched_cells"], 1)
        self.assertEqual(r["conflicts"], [])

    def test_numeric_disagreement_preserves_both_values(self):
        l = record(table(["S.No", "T (s)"], [[1, 1.27]]), ocr={"avg_confidence": .99})
        r = record(table(["S.No", "T (s)"], [[1, 1.72]]), ocr={"avg_confidence": .99})
        before = copy.deepcopy((l,r))
        report = detect_conflicts(l,r)
        self.assertEqual(report["status"], "CONFLICTS_FOUND")
        c = report["conflicts"][0]
        self.assertEqual(c["type"], "NUMERIC_DISAGREEMENT")
        self.assertEqual([o["value"] for o in c["observations"]], [1.27, 1.72])
        self.assertEqual([o["attempt"] for o in c["observations"]], ["raw", "processed"])
        self.assertEqual(c["observations"][0]["field_path"], "tables[0].rows[0][1]")
        self.assertEqual((l,r), before)

    def test_reordered_rows_and_columns(self):
        l = record(table(["S.No", "Voltage (V)", "Current (A)"], [[1,3,.1], [2,4,.2]]))
        r = record(table(["Current (A)", "S.No", "Voltage (V)"], [[.2,2,4], [.1,1,3]]))
        report = detect_conflicts(l,r)
        self.assertEqual(report["status"], "AGREEMENT")
        self.assertEqual(report["summary"]["matched_rows"], 2)
        self.assertEqual(report["summary"]["matched_cells"], 4)

    def test_reordered_tables(self):
        a = table(["S.No", "Voltage (V)"], [[1,3]], "Side A")
        b = table(["S.No", "Voltage (V)"], [[1,5]], "Side B")
        r = detect_conflicts(record(a,b), record(b,a))
        self.assertEqual(r["status"], "AGREEMENT")
        self.assertEqual(r["summary"]["matched_tables"], 2)

    def test_different_row_counts_compare_only_matching_keys(self):
        l = record(table(["S.No","Reading (V)"], [[1,3],[2,4]]))
        r = record(table(["S.No","Reading (V)"], [[2,4]]))
        report = detect_conflicts(l,r)
        self.assertIn("ROW_COUNT_DISAGREEMENT", types(report))
        self.assertIn("ROW_KEY_SET_DISAGREEMENT", types(report))
        self.assertNotIn("NUMERIC_DISAGREEMENT", types(report))
        self.assertEqual(report["summary"]["matched_rows"], 1)

    def test_row_keys_absent_never_zip_by_position(self):
        l = record(table(["Voltage (V)","Current (A)"], [[1,.1],[2,.2]]))
        r = record(table(["Voltage (V)","Current (A)"], [[2,.2],[1,.1]]))
        report = detect_conflicts(l,r)
        self.assertEqual(report["status"], "INCONCLUSIVE")
        self.assertEqual(report["summary"]["matched_rows"], 0)
        self.assertIn("ROW_ALIGNMENT_UNCERTAIN", [i["type"] for i in report["alignment_issues"]])

    def test_duplicate_identifiers_are_unaligned(self):
        l = record(table(["S.No","T (s)"], [[1,1],[1,2]]))
        r = record(table(["S.No","T (s)"], [[1,1],[1,3]]))
        report = detect_conflicts(l,r)
        self.assertEqual(report["status"], "INCONCLUSIVE")
        self.assertNotIn("NUMERIC_DISAGREEMENT", types(report))

    def test_malformed_row_is_unaligned(self):
        l = record(table(["S.No","T (s)"], [[1]]))
        r = record(table(["S.No","T (s)"], [[1,2]]))
        self.assertEqual(detect_conflicts(l,r)["status"], "INCONCLUSIVE")

    def test_unknown_placeholder_table_never_assumed_same(self):
        l = record(table(["Column 1","Column 2"], [[1,2]], None))
        r = record(table(["Column 1","Column 2"], [[1,3]], None))
        report = detect_conflicts(l,r)
        self.assertEqual(report["status"], "INCONCLUSIVE")
        self.assertEqual(report["summary"]["matched_tables"], 0)

    def test_manual_row_key(self):
        l = record(table(["Specimen","Mass (g)"], [["A",23],["B",24]]))
        r = record(table(["Specimen","Mass (g)"], [["B",25],["A",23]]))
        report = detect_conflicts(l,r,row_key_headers=["Specimen"])
        self.assertEqual(types(report), ["NUMERIC_DISAGREEMENT"])
        self.assertEqual(report["conflicts"][0]["row_alignment"], "caller_confirmed_key")
        self.assertEqual(report["conflicts"][0]["row_key"], "B")

    def test_missing_value(self):
        l = record(table(["S.No","T (s)"], [[1,None]]))
        r = record(table(["S.No","T (s)"], [[1,1.27]]))
        self.assertEqual(types(detect_conflicts(l,r)), ["MISSING_VALUE"])

    def test_wrong_format(self):
        l = record(table(["S.No","Current (mA)"], [[1,"G4"]]))
        r = record(table(["S.No","Current (mA)"], [[1,64]]))
        self.assertEqual(types(detect_conflicts(l,r)), ["VALUE_FORMAT_DISAGREEMENT"])

    def test_units_not_guessed(self):
        l = record(table(["S.No","Current (A)"], [[1,.1]]))
        r = record(table(["S.No","Current (mA)"], [[1,100]]))
        report = detect_conflicts(l,r)
        self.assertIn("COLUMN_SET_DISAGREEMENT", types(report))
        self.assertNotIn("NUMERIC_DISAGREEMENT", types(report))

    def test_titleless_unique_headers(self):
        l = record(table(["S.No","T (s)"], [[1,1.2]], None))
        r = record(table(["S.No","T (s)"], [[1,1.3]], None))
        report = detect_conflicts(l,r)
        self.assertEqual(types(report), ["NUMERIC_DISAGREEMENT"])
        self.assertEqual(report["conflicts"][0]["table_alignment"], "unique_exact_informative_header_set")

    def test_distinct_titles_not_assumed_same_table(self):
        l = record(table(["S.No","T (s)"], [[1,1.2]], "A"))
        r = record(table(["S.No","T (s)"], [[1,1.3]], "B"))
        report = detect_conflicts(l,r)
        self.assertEqual(report["status"], "INCONCLUSIVE")

    def test_text_and_equipment_order(self):
        l = record(aim="Measure  voltage",equipment=["battery","wire"])
        r = record(aim="Measure voltage",equipment=["wire","battery"])
        self.assertEqual(detect_conflicts(l,r)["status"], "AGREEMENT")

    def test_text_disagreement(self):
        report = detect_conflicts(record(aim="Measure voltage"),record(aim="Measure current"))
        self.assertEqual(types(report), ["TEXT_DISAGREEMENT"])

    def test_empty_records_not_fake_agreement(self):
        self.assertEqual(detect_conflicts(record(),record())["status"], "NOT_APPLICABLE")

    def test_count_mismatch(self):
        rep = detect_conflicts(record(table(["S.No","T (s)"], [[1,1.2]])),record())
        self.assertIn("TABLE_COUNT_DISAGREEMENT", types(rep))


if __name__ == "__main__":
    unittest.main()

import copy
import unittest

from src.validation import validate_record


def result(headers, rows, experiment=None):
    source = {"experiment_name": experiment, "tables": [{"columns": headers, "rows": rows}]}
    before = copy.deepcopy(source)
    report = validate_record(source)
    assert source == before
    return report


def checks(report, rule):
    return [c for c in report["checks"] if c["rule_id"] == rule]


class ValidationV2Tests(unittest.TestCase):
    def test_table_only_is_not_verified(self):
        report = result(["Column 1", "Column 2"], [[1, 2]])
        self.assertEqual(report["structural_status"], "PASS")
        self.assertEqual(report["scientific_status"], "NOT_APPLICABLE")
        self.assertEqual(report["status"], "WARNING")
        self.assertTrue(report["review_required"])

    def test_no_equation_inferred_from_numbers(self):
        report = result(["Column 1", "Column 2", "Column 3"], [[1, 10, 1]], "Simple pendulum")
        self.assertFalse(checks(report, "PEN001"))

    def test_damaged_pendulum_headers_provisional(self):
        report = result(["∠(cm)", "10 sisings (s)", "r(s)"], [[20, 9.0, .9]], "The simple penctitum")
        check = checks(report, "PEN001")[0]
        self.assertEqual(check["status"], "WARNING")
        self.assertEqual(check["arithmetic_outcome"], "PASS")
        self.assertEqual(check["mapping_status"], "tentative")
        self.assertEqual(check["header_evidence"][1]["source_text"], "r(s)")

    def test_damaged_pendulum_wrong_value_provisional_warning(self):
        report = result(["Length (cm)", "10 sisings (s)", "r(s)"], [[40, 12.7, 1.72]], "Simple pendulum")
        check = checks(report, "PEN001")[0]
        self.assertEqual(check["arithmetic_outcome"], "FAIL")
        self.assertEqual(check["status"], "WARNING")
        self.assertAlmostEqual(check["expected"], 1.27)

    def test_high_confidence_strict_relation_still_fails(self):
        r = {"ocr": {"avg_confidence": 0.99}, "tables": [{
            "columns": ["10 swings (s)", "T (s)"], "rows": [[12.7, 1.72]]
        }]}
        self.assertEqual(validate_record(r)["status"], "FAIL")

    def test_timing_count_header_recovery_is_not_definite(self):
        report = result(["Length of pndulum,(/cm", "Time for 2ocomplte oscillations,/s +1",
                         "$t}$", "taveragl", "T/s", "$T^{2}{2}$"],
                        [[30, 23, 23.4, 23.2, 1.16, 1.35]])
        check = checks(report, "PEN001")[0]
        self.assertEqual(check["mapping_status"], "tentative")
        self.assertAlmostEqual(check["expected"], 1.16)
        self.assertIn("tables[0].rows[0][3]", check["field_paths"])

    def test_new_count_not_hardcoded(self):
        report = result(["length (cm)", "15 sisings (s)", "r(s)"], [[40, 18, 1.2]],
                        "Simple pendulum")
        self.assertAlmostEqual(checks(report, "PEN001")[0]["expected"], 1.2)

    def test_mixed_units_not_silently_converted(self):
        report = result(["10 swings (ms)", "T (s)"], [[9000, .9]], "Simple pendulum")
        self.assertFalse(checks(report, "PEN001"))

    def test_lens_damaged_headers(self):
        report = result(["sNo Ogject Distance (w) cm", "Image Distamce (v) em",
                         "x=u+v (cm)", "Column 4"],
                        [["30.0cm","32.1cm","62.1cm","15.5cm"]])
        check = checks(report, "LEN001")[0]
        self.assertEqual(check["arithmetic_outcome"], "PASS")
        self.assertEqual(check["mapping_status"], "tentative")
        self.assertFalse(checks(report, "LEN003"))

    def test_lens_provisional_does_not_guess_mm(self):
        report = result(["Ogject Distance (u) cm", "Image Distamce (v) mm", "x=u+v (cm)"],
                        [[30, 321, 62.1]])
        self.assertFalse(checks(report, "LEN001"))

    def test_two_adjacent_current_groups(self):
        report = result(["Voltage V","mA","Current A","Voltage V","mA","Current A"],
                        [[2, 40.2, .0402, 1, 7, 2.093]])
        electrical = checks(report, "OHM001")
        self.assertEqual([c["status"] for c in electrical], ["PASS", "FAIL"])
        self.assertEqual(electrical[1]["field_paths"], ["tables[0].rows[0][4]", "tables[0].rows[0][5]"])

    def test_unrelated_duplicate_units_do_not_pair(self):
        report = result(["mA", "Current A", "Gap", "mA", "Current A"],
                        [[100, .1, 4, 200, .2]])
        self.assertFalse(checks(report, "OHM001"))

    def test_unit_suffix_strict(self):
        report = result(["Voltage (V)", "Current (A)", "V/I = R"], [["0.5V", "0.25 A", "2 Ω"]])
        self.assertEqual(checks(report, "OHM002")[0]["status"], "PASS")

    def test_bad_wavelength_not_repaired(self):
        report = result(["Wavelength (nm)", "Yellow Dye"], [["4000m", .109], ["420nm", .111]])
        self.assertEqual(len(checks(report, "GEN006")), 1)
        self.assertEqual(report["scientific_status"], "NOT_APPLICABLE")


if __name__ == "__main__":
    unittest.main()

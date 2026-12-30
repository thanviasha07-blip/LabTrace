import copy
import unittest

from src.validation import validate_record


def record(columns, rows, title=None):
    return {"tables": [{"title": title, "columns": columns, "rows": rows}]}


def checks(report, rule):
    return [check for check in report["checks"] if check["rule_id"] == rule]


class ValidationTests(unittest.TestCase):
    def test_pendulum_valid(self):
        r = record(["L (cm)", "10 swings (s)", "T (s)"], [[20, 9.0, .9], [40, 12.7, 1.27]])
        report = validate_record(r)
        self.assertEqual(report["scientific_status"], "PASS")
        self.assertEqual(len(checks(report, "PEN001")), 2)

    def test_high_confidence_wrong_measurement(self):
        r = record(["L (cm)", "10 swings (s)", "T (s)"], [[40, 12.7, 1.72]])
        r["ocr"] = {"avg_confidence": .99}
        original = copy.deepcopy(r)
        report = validate_record(r)
        result = checks(report, "PEN001")[0]
        self.assertEqual(report["status"], "FAIL")
        self.assertAlmostEqual(result["expected"], 1.27)
        self.assertEqual(result["observed"], 1.72)
        self.assertIn("tables[0].rows[0][2]", result["field_paths"])
        self.assertEqual(r, original)

    def test_twenty_oscillations_not_hardcoded(self):
        r = record(["Length of pendulum l/cm", "Time for 20 complete oscillations t1/s",
                    "Time for 20 complete oscillations t2/s",
                    "Time for 20 complete oscillations t average/s", "T/s", "T²/s²"],
                   [[20, 20, 20, 20, 1, 1]])
        result = validate_record(r)
        self.assertEqual(checks(result, "PEN001")[0]["status"], "PASS")
        self.assertEqual(checks(result, "PEN002")[0]["status"], "PASS")
        self.assertEqual(checks(result, "PEN003")[0]["status"], "PASS")

    def test_mean_and_square(self):
        r = record(["SN", "Time reading 1 (s)", "Time reading 2 (s)", "Mean time (s)",
                    "Time period T (s)", "l (cm)", "T^2 (s^2)", "lT^2 (cm*s^2)"],
                   [[1, 11.25, 11.18, 11.22, 1.6, 45, 2.56, 115.2]])
        result = validate_record(r)
        self.assertEqual(checks(result, "PEN002")[0]["status"], "PASS")
        self.assertEqual(checks(result, "PEN003")[0]["status"], "PASS")
        self.assertEqual(checks(result, "PEN001"), [])

    def test_unknown_oscillation_count(self):
        r = record(["Length (cm)", "Time (s)", "T (s)"], [[20, 10, 1]])
        report = validate_record(r)
        self.assertEqual(report["scientific_status"], "NOT_APPLICABLE")
        self.assertFalse(checks(report, "PEN001"))

    def test_unknown_timing_units(self):
        r = record(["Length", "Time for 10 oscillations t1", "Time for 10 oscillations t2",
                    "Time for one oscillation T"], [[35, 10.81, 12.17, 2.298]])
        self.assertEqual(validate_record(r)["scientific_status"], "NOT_APPLICABLE")

    def test_lens_explicit_relations(self):
        r = record(["Serial No.", "u (cm)", "v (cm)", "p = uv", "q = u+v", "f = p/q"],
                   [[1, 60, 15, 900, 75, 12]])
        report = validate_record(r)
        for rule in ("LEN001", "LEN002", "LEN003"):
            self.assertEqual(checks(report, rule)[0]["status"], "PASS")

    def test_lens_wrong_sum(self):
        r = record(["Serial number", "Object distance u (cm)", "Image distance v (cm)",
                    "x = u + v (cm)", "y = u * v (cm^2)", "f = y/x (cm)"],
                   [[1, 30, 32.1, 72.1, 963, 15.5]])
        self.assertIn("LEN001", validate_record(r)["failed_rules"])

    def test_vernier(self):
        r = record(["S.No", "MSR a (cm)", "Vernier coincidence (n)",
                    "Fractional reading b = n x LC (cm)", "Total reading a+b (cm)"],
                   [[1, 2.5, 6, .06, 2.56]], "Table 2: Cylinder (LC = 0.01 cm)")
        report = validate_record(r)
        self.assertEqual(checks(report, "VER001")[0]["status"], "PASS")
        self.assertEqual(checks(report, "VER002")[0]["status"], "PASS")

    def test_missing_least_count(self):
        r = record(["MSR a (cm)", "Vernier coincidence (n)", "Fractional reading b = n x LC (cm)",
                    "Total reading a+b (cm)"], [[2.5, 6, .06, 2.56]])
        report = validate_record(r)
        self.assertEqual(checks(report, "VER001")[0]["status"], "WARNING")
        self.assertEqual(checks(report, "VER002")[0]["status"], "PASS")

    def test_ohm_conversion(self):
        r = record(["Voltage (V)", "Current (mA)", "Current (A)"], [[1, 5.13, .005], [2, 10, .09]])
        report = validate_record(r)
        self.assertEqual([c["status"] for c in checks(report, "OHM001")], ["PASS", "FAIL"])

    def test_ohm_corrected_columns(self):
        r = record(["S.No.", "Ammeter Readings I (Ampere) Observed",
                    "Ammeter Readings I (Ampere) Corrected",
                    "Voltmeter Readings V (volt) Observed",
                    "Voltmeter Readings V (volt) Corrected", "V/I = R"],
                   [[1, "5 × 0.05 = 0.25 A", .25, "10 × 0.05 = 0.50 V", .5, 2]])
        self.assertEqual(checks(validate_record(r), "OHM002")[0]["status"], "PASS")

    def test_zero_division(self):
        r = record(["Voltage (V)", "Current (A)", "V/I = R"], [[0, 0, 2]])
        report = validate_record(r)
        self.assertEqual(checks(report, "GEN004")[0]["status"], "WARNING")
        self.assertEqual(report["scientific_status"], "WARNING")

    def test_invalid_numeric_measurement(self):
        r = record(["10 swings (s)", "T (s)"], [["9O", 9]])
        self.assertIn("PEN001", validate_record(r)["failed_rules"])

    def test_missing_measurement(self):
        r = record(["10 swings (s)", "T (s)"], [[10, None]])
        report = validate_record(r)
        self.assertEqual(report["status"], "WARNING")
        self.assertEqual(checks(report, "PEN001")[0]["status"], "WARNING")

    def test_wrong_row_width(self):
        r = record(["Voltage (V)", "Current (A)"], [[1]])
        self.assertIn("GEN003", validate_record(r)["failed_rules"])

    def test_no_tables_is_not_a_fake_pass(self):
        self.assertEqual(validate_record({"tables": []})["status"], "NOT_APPLICABLE")

    def test_ambiguous_duplicate_headers(self):
        r = record(["Voltage (V)", "Current (A)", "Current (A)", "V/I = R"], [[4, 2, 9, 2]])
        self.assertEqual(validate_record(r)["scientific_status"], "NOT_APPLICABLE")

    def test_unknown_schema(self):
        self.assertEqual(validate_record({"tables": "garbage"})["status"], "FAIL")

    def test_finite_measurements(self):
        r = record(["Voltage (V)", "Current (A)", "V/I = R"], [[float("nan"), 1, 2]])
        self.assertIn("GEN001", validate_record(r)["failed_rules"])


if __name__ == "__main__":
    unittest.main()

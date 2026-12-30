# LabTrace — independent validation rules V2 (Week 2)

## Interface

`from src.validation import validate_record`

`validate_record(record)` consumes the existing extraction schema, returns a separate
JSON-compatible report, and does not modify the record. It does not access the ground-truth
dataset, model confidence, OCR engines, or LLMs.

- `status`: FAIL overrides WARNING, which overrides PASS, then NOT_APPLICABLE.
  A structurally intact table with no supported scientific relation now returns WARNING
  overall, rather than suggesting scientific success.
- `structural_status`: general schema, formatting and table-structure checks.
- `scientific_status`: priority of scientific relation checks only. NOT_APPLICABLE means
  no supported relation was evaluated, not scientific correctness.
- `review_required`: true unless the overall result is PASS.
- `coverage`: counts explicit and tentative relation attempts and tables with usable
  headers/rows but no supported scientific relation. An attempt may fail or abstain; it
  does not mean the numerical value was verified.
- `failed_rules`: unique IDs for failures.
- `summary`: counts of individual checks, not number of verified documents.
- `checks`: rule IDs, explanations, extracted field paths, and for numeric checks,
  expected, observed, absolute_error and tolerance.
- The evidence paths identify extracted fields, not OCR bounding boxes. The confidence/evidence
  module must link them to source text separately.

## Rule catalogue

| ID | Relation/check | Applicability and tolerance |
|---|---|---|
| GEN001 | Schema and scalar types | Malformed records, non-text headers and invalid scalar types fail. Plain numeric strings are accepted as operands; ambiguous OCR strings fail when numeric operands are required. |
| GEN002 | Missing measurements | Null/blank cells and empty tables warn. Optional text fields are not required to be present. |
| GEN003 | Table dimensions | Each data row must have the same width as the headers; no tables is not applicable. |
| GEN004 | Zero denominator | Undefined calculation warns; no substitute value is generated. |
| GEN005 | Scientific rule coverage | Not applicable when headers do not establish a supported relation. |
| GEN006 | Numeric wavelength format | A clearly labelled wavelength (nm) must have a numeric value, with optional literal nm suffix. |
| PEN001 | Period = total or mean trial time / explicit oscillation count | Timing and period must be explicitly seconds. Absolute tolerance 0.015 s. |
| PEN002 | Mean of two time readings | Explicit trial and mean headers in seconds. Absolute tolerance 0.015 s. |
| PEN003 | T² = T × T | Period and square must identify second and second-squared units. Absolute tolerance 0.04 s². |
| LEN001 | Sum = u + v | Object/image distances identifiable in cm; declared sum. Absolute tolerance 0.15 cm. |
| LEN002 | Product = u × v | Object/image distances identifiable in cm; declared product. Larger of 1 cm² and 0.2% of expected. |
| LEN003 | Focal length = product / sum | Only explicit positive-distance-style algebra; no assumed lens sign convention. Absolute tolerance 0.06 cm. |
| VER001 | Fractional reading = n × LC | Least count explicitly printed in title in cm. Absolute tolerance 0.005 cm. |
| VER002 | Total reading = MSR + fractional reading | Both operands identified in cm. Absolute tolerance 0.005 cm. |
| OHM001 | A = mA / 1000 | Both current unit headers explicitly present. Absolute tolerance 0.001 A. |
| OHM002 | R = V / I | Explicit resistance relation, volts and amperes; corrected readings selected over observed text. Larger of 0.05 Ω and 1% of expected. |

Tolerances are provisional engineering defaults, accounting for printed rounding/truncation.
They should be reviewed using manually verified examples, not silently tuned to make a
benchmark pass. They are not instrument calibration uncertainties.
The comparison passes when absolute error is no larger than the documented tolerance.

## Header recognition and confidence in mappings

V2 keeps the exact header rules, and adds conservative recovery from damaged OCR headers:

- Literal, matching unit suffixes on measurements can be parsed for a named relation.
  No substitution of OCR-confused digits, punctuation, or unit changes is performed.
- Repeated adjacent mA and A columns can be checked within their own group when
  preceded by a voltage heading. They are not paired using numerical similarity.
- Pendulum context, a timing-count label, seconds markers and a unique period or
  single-letter candidate may support a tentative time-period relation. Character
  similarity uses SequenceMatcher; for the weaker "simple pendulum" context only,
  the threshold is 0.58 and additional timing evidence is required.
  Count-header O/o-to-zero interpretation and fuzzy timing/mean labels are tentative,
  never treated as confirmed measurements.
- Damaged object/image distance labels with an explicit u+v expression in cm can
  support a tentative sum rule; only a small cm-like unit alias set is permitted
  and real alternative units are excluded.
- Each comparison carries `mapping_status`, `header_evidence` (extracted header
  text and path, **not** mapped OCR box evidence), and, when computed,
  `arithmetic_outcome`. A tentative PASS or FAIL is always reported as WARNING
  with its mapping reason; it requires human confirmation. A definite relation
  may fail despite high OCR confidence.

Do not count tentative matches as confirmed scientific validations. The inferred
header roles are determined without using the row values or ground truth to choose
the mapping. Completely missing headers remain unverified; no column is assigned
because a set of numbers happens to satisfy an equation.

## Limits and verification

Rules cannot prove measured values are true. Inconsistent extracted data may reflect
an OCR error, a source calculation error, header recognition error, or unexpected units.
Even a perfectly confident OCR result can fail. A consistent but factually wrong table
may pass arithmetic. Do not automatically change the source or extracted measurement.

The rule matcher is intentionally conservative; unclear units, duplicate header roles,
or unsupported formulas may prevent a scientific check. The initial version supports
explicit pendulum, lens, Vernier and electrical relationships. It does not infer sagitta
pitch/least count, resistance from nominal values, or experimental constants from
experiment names. Some handwritten OCR headers will not match.

Tests use synthetic, manually defined cases, including a deliberately wrong high-confidence
period, missing values, zero denominators, unsupported tables and ambiguous headers.
V2 adds 14 regression tests, retaining the previous 20. Some tests use extracted
header snippets pasted during development; they are not unseen evaluations.
Run: `python -m unittest discover -s tests -p 'test_validation*.py' -v`.

Integration, dataset-wide verification, cross-attempt conflict detection and independent
teammate buddy checks are subsequent work.

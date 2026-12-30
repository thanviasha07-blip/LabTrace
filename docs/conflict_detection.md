# LabTrace — conflict detection (Week 2)

## Interface

`from src.conflicts import detect_conflicts`

`report = detect_conflicts(raw_record, processed_record, left_name="raw", right_name="processed")`

The inputs must be two extraction attempts of the same record, or documents a human
has established describe the same observation. The caller supplies that association;
the module does not decide whether unrelated experiments are comparable.

The output is separate from the original records. It contains `status`, `review_required`,
`attempts`, `summary`, `conflicts` and `alignment_issues`. A conflict has a reason,
type, ID and both original extracted values with their attempt labels and field paths.
For matched table cells it also includes the raw extracted row key, column header,
and alignment method. Field paths locate the extracted data, **not** the original
image or OCR boxes; source provenance from the evidence module must be attached
during integration.

## Matching policy

- Text fields are compared after Unicode NFKC and whitespace normalization; case and
  punctuation remain significant because they can carry scientific meaning. A textual
  disagreement is not necessarily a factual contradiction.
- List fields are compared as whole ordered lists (equipment order is ignored);
  individual items are not guessed from their positions.
- Tables match by unique exact normalized title, or by a unique exact set of
  informative headers when both titles are compatible. Different nonempty titles
  without independent association do not authorize header-only matching.
- Headers must be shared, informative and unique; placeholders, blanks and duplicate
  headings cannot establish a column mapping. Schema mismatches are reported.
- Rows match using a unique numeric serial/trial/reading identifier or an explicitly
  identifiable length or wavelength column. Both tables must have complete unique
  keys and valid-width rows. A caller can supply a confirmed key name using
  `row_key_headers=["Specimen"]` for otherwise unrecognized identifiers, including
  text IDs. Equal-rank competing usable keys are ambiguous. Matching uses exact
  keys, not approximate distances, row position or arithmetic consistency.
- Only paired rows and shared columns are compared. Row-count/key mismatches are
  separately reported; a missing row is not forced into a match.
- Numeric strings and JSON numbers compare by Decimal equality. A literal matching
  unit suffix may be stripped only when the header explicitly declares that unit.
  No digit repair, unit conversion, arbitrary tolerance, or rounding is applied.
- Missing values in both attempts do not count as agreement. A value present in
  only one attempt is a conflict. No value is overwritten or chosen as correct.

## Result statuses

| Status | Meaning |
|---|---|
| CONFLICTS_FOUND | At least one recorded discrepancy, regardless of alignment gaps. |
| INCONCLUSIVE | No confirmed discrepancy within compared fields, but unresolved alignment. |
| AGREEMENT | All comparable nonmissing values match and no alignment issues were raised. |
| NOT_APPLICABLE | No comparable nonmissing information and no discrepancies. |

Agreement is not proof that both OCR attempts are correct. Numeric disagreements
must be reviewed; text disagreements may be harmless spelling/format changes.
A conflict is not an accuracy score.

## Report counts

`compared_fields` includes scalar/list/title fields and safely matched measurements
where at least one value is present. `matched_cells` excludes row-key columns and
cells missing on both sides. `alignment_issue_count` is separate from actual
conflict counts. A missing or unaligned table may produce an alignment issue even
when no cell-level disagreement can be established.

## Running

Unit tests:
`python -m unittest discover -s tests -p 'test_conflicts.py' -v`

Compare cached raw/processed JSON pairs (no OCR reruns):
`python benchmark_conflicts.py`

The default searches for matching sample names under outputs/benchmark, with
suffixes _raw.json and _processed.json. Supply explicit directory, suffix and
attempt-name arguments for other saved comparisons. The report is written to
outputs/conflict_report.json by default.

The 19 tests are synthetic, including high-confidence conflicting data, reordered
rows/tables/columns, missing values, unknown layouts, mutually exclusive units,
and a user-confirmed key. Actual cached extraction benchmarking and independent
buddy checks are still required. This module does not change pipeline.py,
validation.py or dashboard.py.

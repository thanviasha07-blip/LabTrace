# LabTrace — Verification Checks & Judge Demo Guide

This document coordinates the verification contract across Members 1, 2, and 3.

## 1. Module Status & Ownership

| Module | Owner | Status | Tests |
|---|---|---|---|
| `src/validation.py` | Member 1 | Implemented (PEN, LEN, VER, OHM, GEN rules) | `tests/test_validation.py`, `tests/test_validation_v2.py` |
| `src/conflicts.py` | Member 1 | Implemented (exact key matching, no positional guessing) | `tests/test_conflicts.py` |
| `src/evidence.py` | Member 2 | Implemented (exact/numeric/partial/ambiguous matching + bbox attachment) | `tests/test_evidence.py` |
| `src/confidence.py` | Member 2 | Implemented (4-component formula + image quality degradation) | `tests/test_confidence.py` |
| `src/verification.py` | Member 3 | Implemented (unified verification orchestrator) | `tests/test_verification.py` |
| `src/pipeline.py` | Member 3 | Upgraded (`--verify`, `--compare`, backwards compatible) | `tests/test_ocr.py`, `tests/test_preprocess.py` |
| `dashboard.py` | Member 3 | Implemented (confidence, validation, failed rules, conflicts, evidence overlays) | Manual Streamlit smoke test |

**Latest test run:** `114 passed in 1.25s` (`python -m pytest tests/ -v`).

## 2. Implemented Scientific & Structural Rules (`src/validation.py`)

| Rule ID | Check | Notes |
|---|---|---|
| `GEN001`–`GEN006` | Schema, missing measurements, row widths, zero division, rule coverage, wavelength format | Never silently repairs digits |
| `PEN001`–`PEN003` | Simple pendulum: `T = t/n`, mean of readings, `T² = T × T` | Provisional tolerant recovery for damaged headers |
| `LEN001`–`LEN003` | Convex lens: `u + v`, `u × v`, `f = uv / (u + v)` | Positive-distance algebra; no assumed sign convention |
| `VER001`–`VER002` | Vernier calipers: `n × LC`, `MSR + fractional` | Requires explicit `LC` in title |
| `OHM001`–`OHM002` | Ohm's law: `A = mA / 1000`, `R = V / I` | Handles adjacent repeated current groups |
| *Pending* | Spherometer: `R = l²/(6h) + h/2` | Sample fixtures (`sample29`–`sample30`) included; rule to be added in `src/validation.py` |

## 3. Confidence Formula & Flags (`src/confidence.py`)

```text
confidence = 0.40 * S_ocr + 0.25 * S_agree + 0.20 * S_fmt + 0.15 * S_img
```

- Levels: `HIGH` (`>= 0.80`), `MEDIUM` (`0.55–0.79`), `LOW` (`< 0.55`), `MISSING`.
- Flags: `missing`, `low_confidence`, `ambiguous_evidence`, `conflict`, `format_warning`, `ocr_confidence_missing`, `poor_image_quality`.
- Ambiguous evidence applies a `0.85` multiplier.

## 4. Dataset Verification Summary (`dataset/MANIFEST.md`)

- **31 total labelled files** (**30 unique images** + 1 pre-existing duplicate `sample06`).
- **19 original unique dev photos** (`sample01`–`sample20`, minus dup) + **11 synthetic verification & stress samples** (`sample21`–`sample31`).
- **Deliberately erroneous records** verified to trigger `FAIL`: `sample22` (pendulum), `sample24` (Ohm's law), `sample26` (convex lens), `sample28` (Vernier calipers), `sample30` (spherometer structural/missing error).
- **Conflict demo pairs** (`dataset/conflicts/`): `pendulum_conflict_pair.json` (`11` conflicts) and `ohms_law_conflict_pair.json` (`7` conflicts).

## 5. Judge Demo Checklist (5 Minutes)

1. Launch `streamlit run dashboard.py`.
2. **Valid physics proof:** Select `sample21.json` (Simple Pendulum) or `sample25.json` (Convex Lens) → show `PASS` validation & high confidence.
3. **Catching a wrong calculation:** Select `sample22.json` (Pendulum error) or `sample24.json` (Ohm's law error) → open **Validation & Failed Rules** tab and show exact `Expected` vs `Observed` vs `Tolerance`.
4. **Conflict detection + Bounding-box Evidence:** Switch to **Conflict pair**, pick `pendulum_conflict_pair.json` → show **Conflicts** tab (11 disagreements) and **Source Evidence** tab (bounding-box overlay highlighting flagged regions in red).
5. **Benchmark Proof:** Open **Dataset & Benchmark** tab → show 30 unique samples, validation breakdown, and image-quality degradation table (clean `0.92` vs blurred `0.53` vs noisy `0.74`).

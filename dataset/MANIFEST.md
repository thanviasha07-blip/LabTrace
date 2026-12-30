# LabTrace Dataset Manifest

Total files: **31** (`sample01`–`sample31`)  
Unique images: **30** (`sample06` is a pre-existing duplicate from the initial 20-file dev set)

## Original Development Set (`sample01`–`sample20`)
- 20 labelled image/JSON pairs (19 unique images) from the initial development dataset.
- Used for baseline PaddleOCR extraction benchmarking (`reports/paddleocr_v6_development.json`).

## Synthetic Validation, Error & Conflict Set (`sample21`–`sample31`)
Clearly marked **synthetic** images generated deterministically to ensure coverage of all five physics experiments, deliberately erroneous measurements, and conflict detection:

| Sample | Experiment | Type | Expected Validation Outcome |
|---|---|---|---|
| `sample21` | Simple Pendulum | Synthetic Valid | `PASS` (`PEN001`–`PEN003`) |
| `sample22` | Simple Pendulum | Synthetic Error (`T` & `T²` wrong) | `FAIL` (`PEN001`, `PEN003`) |
| `sample23` | Ohm's Law | Synthetic Valid | `PASS` (`OHM001`–`OHM002`) |
| `sample24` | Ohm's Law | Synthetic Error (`mA→A` & `R` wrong) | `FAIL` (`OHM001`, `OHM002`) |
| `sample25` | Convex Lens | Synthetic Valid | `PASS` (`LEN001`–`LEN003`) |
| `sample26` | Convex Lens | Synthetic Error (`u+v` & `f` wrong) | `FAIL` (`LEN001`, `LEN003`) |
| `sample27` | Vernier Calipers | Synthetic Valid | `PASS` (`VER001`–`VER002`) |
| `sample28` | Vernier Calipers | Synthetic Error (total & fractional wrong) | `FAIL` (`VER001`, `VER002`) |
| `sample29` | Spherometer | Synthetic Valid | `WARNING` (`GEN005` — spherometer rule pending) |
| `sample30` | Spherometer | Synthetic Error (row width & missing cell) | `FAIL` (`GEN003`) |
| `sample31` | Simple Pendulum | Synthetic Conflict Alternate (vs `sample21`) | Paired in `dataset/conflicts/pendulum_conflict_pair.json` |

## Conflict Pairs (`dataset/conflicts/`)
- `pendulum_conflict_pair.json`: `sample21` (raw) vs `sample31` (processed) with embedded OCR bounding boxes.
- `ohms_law_conflict_pair.json`: `sample23` (raw) vs `sample24` (processed) with embedded OCR bounding boxes.

# BANKING77 classical pilot — 2026-12-29

**Exploratory measurements only; no transformer or official test results.** Original PolyAI BANKING77 train CSV checksum matched the published data metadata. License: CC BY 4.0; cite Casanueva et al., 2020 (https://doi.org/10.18653/v1/2020.nlp4convai-1.5). Original test set remains unevaluated.

## Dataset audit
10,003 source rows; 77 classes. Removed four same-label normalized duplicates; no conflicting normalized duplicates. 9,999 retained rows: 6,499 training, 1,499 calibration, 1,000 reserved routing, 1,001 pilot holdout. All 77 classes present across partitions. Near-duplicate audit remains pending. Only one fixed seed (42).

## Actual measurements

| Metric | TF-IDF Logistic Regression | TF-IDF Linear SVM |
|---|---:|---:|
| Clean macro F1 | 0.861106 | 0.864174 |
| Clean accuracy | 0.858142 | 0.865135 |
| Clean calibrated ECE (15 bins) | 0.031601 | 0.033591 |
| Clean calibrated NLL | 0.503642 | 0.534519 |
| Macro F1 at nominal 30% character swap | 0.724786 | 0.740315 |
| Macro F1 drop (absolute pp) | 13.63 | 12.39 |

Paired stratified bootstrap (1,000 resamples): SVM minus logistic regression macro F1 difference +0.31 percentage points; 95% interval −0.96 to +1.58 pp. This does not establish superiority and does not capture variation across independent training seeds. No formal hypothesis decision is made.

Temperature scaling fitted on calibration only, then evaluated on the internal holdout. Logistic regression ECE moved from 0.3015 to 0.0316; SVM softmax of decision margins (a heuristic score transformation, not native probabilities) moved from 0.7949 to 0.0336. Neither is a guaranteed probability of correctness, and lower fitted calibration error need not generalize.

The 30% swap scenario changed 31.24% of eligible words after per-document rounding. Lower nominal corruption levels can produce zero changes for short texts; actual achieved rates are recorded. Casing changes leave these word-vectorizer baselines unchanged because the vectorizer lowercases inputs. Label preservation was not independently audited, so corruption findings are preliminary.

## Cost limits
The script measured warm batch-one vectorization + classifier calls on a shared CPU, 300 inputs per model, one numerical-library thread. It did not measure complete transformer cascade cost, GPU/CPU comparison, energy, memory, or cold-start times. See JSON for local timing; do not generalize from shared machine measurements.

## Reproduce
Run from repository root:
```bash
python -m pip install -r requirements.lock
python -m unittest discover -s tests -v
python -m experiments.run_banking77_pilot --input data/raw/banking77-train.csv --output results/local-reproduction
```
Get original CSV from dataset manifest. Results exported with config hash, implementation file checksums, exact split manifest hash, OS, packages, seed, aggregate scores, per-example predictions and risk coverage. The public summary excludes raw query text and per-example files.

## Next gate
Run one DistilBERT and one DeBERTa pilot using the same source split; benchmark live inference; compare gain routing to confidence and random policies; complete literature and freeze confirmatory protocol. No official test, final claims, submission or public manuscript yet.

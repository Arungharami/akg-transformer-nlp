# TransformerBench AI — Research Project

**Status:** Research design and implementation in progress. **No empirical claims have been validated yet.**

This repository develops a reproducible study of transformer text classification across accuracy, robustness, calibration and inference cost. The primary methodological question is whether a resource-constrained model-selection policy provides meaningful benefits over static alternatives under controlled perturbations and deployment budgets.

## Publication and authorship

**Three-author research project.** Author 1: Arun Kumar Gharami (name supplied by project owner). **Author 2: to be confirmed. Author 3: to be confirmed.** Final authorship order, affiliations, ORCIDs and contributions must be approved by all three authors before submission or DOI registration. Git commit history alone does not establish scholarly authorship. See `docs/AUTHORSHIP.md`.

## Research milestones

1. Conduct a systematic literature and novelty assessment, including 2026 calibration-aware cascades.
2. Record dataset provenance, licenses, class mappings, immutable splits, seeds and checkpoint revisions.
3. Implement TF-IDF + logistic regression and linear SVM as inexpensive baselines.
4. Pilot BERT, DistilBERT, RoBERTa, ALBERT, DeBERTa-v3 and ModernBERT with consistent evaluation and documented tuning budgets.
5. Evaluate clean performance, corruption severity and out-of-domain generalization; audit whether perturbations preserve labels.
6. Measure calibration (NLL, Brier score, ECE, risk-coverage) and evaluate confidence-based cascades against strong-only, small-only and randomized or fixed-budget baselines.
7. Benchmark end-to-end CPU/GPU batch-one latency, throughput, peak memory and model-loading costs. Report both warm and cold deployment assumptions.
8. Repeat independent runs and report uncertainty intervals, paired tests, effect sizes and multiple-comparison handling.
9. Draft manuscript from frozen validated tables, obtain all three authors' approvals, then prepare peer-review and Zenodo packages.

## Experimental integrity

- No results, accuracy figures, DOI values or claims of publication are prefilled.
- Never use test labels to tune models, calibrate thresholds or select routing policies.
- For cascading systems, measure both model calls and total end-to-end cost; include the fallback invocation and any resident-model memory.
- Record failure modes and negative results.
- A Vercel research site may present evidence but is not evidence by itself.
- Keep datasets and models outside Git unless licenses explicitly authorize redistribution.

## Quick start

Use the standard library and scikit-learn baseline in `src/baselines/tfidf_baseline.py` to verify end-to-end metric export. Supply your own labeled CSV with `text,label` columns, or run its built-in synthetic smoke test. **The smoke test is a software check, not research data.**

```bash
python -m pip install -r requirements.txt
python src/baselines/tfidf_baseline.py --smoke-test
python src/baselines/tfidf_baseline.py --input-csv path/to/labeled.csv --output-json results/local-baseline.json
```

See `docs/RESEARCH_PROTOCOL.md` for the design and `docs/AUTHORSHIP.md` for the required three-author approvals. No repository release, publication or production deployment is authorized by this initialization.

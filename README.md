# When Clean Routing Thresholds Fail Under Character Noise

**Arun Kumar Gharami** · Research software · MIT

[Run the study](research/routing-shift/README.md) · [Budget results](research/routing-shift/results.csv) · [Variance decomposition](research/routing-shift/variation.csv) · [Matched comparisons](research/routing-shift/paired.csv)

![Call dispersion as letter repetition increases](research/routing-shift/figures/5.svg)

How much of a routing advantage survives an equal number of calls? This research branch compares five policies on 1,001 internal BANKING77 examples. It also crosses 40 bootstrap fits with 40 tuning samples. Under heavy letter repetition, variation in the fitted router dominates the observed variation in demand. On clean text the cutoff sample matters more. The percentages describe this resampling design.

The classifiers are classical. The repository also contains earlier transformer workflow development. No pretrained transformer benchmark, external test, publication or DOI is claimed.

## V4 research preview

[Experiment protocol](docs/V4_EXPERIMENTAL_PROTOCOL.md) · [Colab notebook](notebooks/TAIF_V4_MASTER.ipynb) · [Next.js lab](lab) · [Evidence](results/pilot/v4) · [Limitations](docs/V4_STATUS.json)

The classical pilot favors direct SVM on clean inputs. Compare fixed thresholds with matched call counts before drawing conclusions about routing. The transformer study awaits execution. Earlier milestones are preserved below.


**Status:** Classical exploratory pilot executed; final scientific validation pending. No transformer or official-test claims.

This repository develops a reproducible study of transformer text classification across accuracy, robustness, calibration and inference cost. The primary methodological question is whether a resource-constrained model-selection policy provides meaningful benefits over static alternatives under controlled perturbations and deployment budgets.

## Publication and authorship

Arun Kumar Gharami is the sole author of this study.

## Research milestones

1. Conduct a systematic literature and novelty assessment, including 2026 calibration-aware cascades.
2. Record dataset provenance, licenses, class mappings, immutable splits, seeds and checkpoint revisions.
3. Implement TF-IDF + logistic regression and linear SVM as inexpensive baselines.
4. Pilot BERT, DistilBERT, RoBERTa, ALBERT, DeBERTa-v3 and ModernBERT with consistent evaluation and documented tuning budgets.
5. Evaluate clean performance, corruption severity and out-of-domain generalization; audit whether perturbations preserve labels.
6. Measure calibration (NLL, Brier score, ECE, risk-coverage) and evaluate confidence-based cascades against strong-only, small-only and randomized or fixed-budget baselines.
7. Benchmark end-to-end CPU/GPU batch-one latency, throughput, peak memory and model-loading costs. Report both warm and cold deployment assumptions.
8. Repeat independent runs and report uncertainty intervals, paired tests, effect sizes and multiple-comparison handling.
9. Draft manuscript from frozen validated tables, verify all claims, then prepare peer-review and Zenodo packages.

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

See `docs/RESEARCH_PROTOCOL.md` for the design and `docs/AUTHORSHIP.md` for attribution. No repository release, publication or production deployment is authorized by this initialization.

## Exploratory milestone: BANKING77 classical baselines

**Not final manuscript results.** The checksum-verified official training file was internally partitioned; the official test set was not evaluated. See [pilot report](docs/PILOT_REPORT.md), [protocol v0.2](docs/RESEARCH_PROTOCOL_V02.md), [scoping literature review](docs/literature_review.md) and [model/data manifest](data/manifests/banking77.json).

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
# Obtain original CSV from the dataset manifest; checksum checked by loader.
python -m experiments.run_banking77_pilot --input data/raw/banking77-train.csv --output results/local-reproduction
```

The [GPU pilot notebook](notebooks/00_banking77_transformer_pilot.ipynb) is prepared for Colab; transformer training and routing efficacy have **not** been measured. Use the pinned revision trainer, inspect results, then freeze confirmatory protocol before official testing.

## V3 · When does escalation help?

[Explore the CPU routing study](docs/V3_REPOSITORY_AUDIT.md) · [Paired GPU notebook](notebooks/TAIF_V3.ipynb) · [Roadmap](docs/V3_IMPLEMENTATION_PLAN.md)

Run from the repository root using the original training file described above.

```sh
python -m experiments.routing_study --input data/raw/banking77-train.csv --output results/local-routing
python -m experiments.check_routing results/local-routing
python -m experiments.build_lab
```

Open website/index.html locally. The viewer reads the reviewed aggregate snapshot in results/pilot/v3 at build time. New runs stay separate. See the notebook for the two-encoder replay. The CPU measurements below apply only to classical models.


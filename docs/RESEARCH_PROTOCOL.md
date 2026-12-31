# Preregisterable research protocol — draft v0.1

**Status:** Proposed methodology. No experiments executed, no results verified.

## Questions
RQ1: What are the clean-data classification and calibration trade-offs of classical and transformer baselines?
RQ2: How do accuracy, calibrated confidence and abstention risk change across controlled text perturbations and severity?
RQ3: Under comparable hardware and task conditions, what is the end-to-end latency/quality Pareto frontier?
RQ4: Does an adaptive small-to-strong cascade meet a prespecified quality margin while reducing measured average inference cost versus static models?
RQ5: How do outcomes vary by dataset, shift, hardware and seed?

## Dataset and split specification
Primary proposals: IMDb (binary sentiment), AG News (four-way topic classification), Banking77 (77-way intent classification). Validate licenses and exact release IDs first. Preserve original test sets and create stratified train/validation splits where necessary. Persist and hash split IDs. Use task-compatible labels only for transfer experiments.

## Models and control groups
Classical: TF-IDF + Logistic Regression, TF-IDF + LinearSVC. Proposed encoders: BERT-base, DistilBERT-base, RoBERTa-base, ALBERT-base-v2, DeBERTa-v3-base, ModernBERT-base. Pin complete checkpoint IDs and revisions. If resource-constrained, start with DistilBERT, DeBERTa and one classical baseline, then scale based on pilot measurements.

## Training protocol
- Prefer 5 prespecified independent seeds; report the effective count and any failures.
- Comparable fixed-budget tuning on validation data; also perform a common-hyperparameter sensitivity check. Equality of hyperparameters alone does not guarantee fair tuning.
- Record tokenizer revisions, max sequence lengths, truncation rates, batch size, precision, optimizer, scheduler, epochs, hardware, library versions, GPU memory, and actual training durations.
- Keep test sets untouched until final frozen evaluation.

## Perturbations
Use character typos/swaps, casing, spacing, deletion, insertion and truncation with explicit denominators and severity levels (0, 5, 10, 15, 20, 30 percent, conditional on operation). Use paired perturbation seeds, log the fraction of modified inputs and audit a stratified sample for label preservation. Report clean and corrupted scores independently.

## Calibration and selective prediction
Report macro-F1, accuracy, per-class F1, log loss, multiclass Brier score, ECE with defined bins, risk–coverage curves and area under the risk–coverage curve. Choose temperature or thresholds on a held-out calibration set and apply the same frozen policy to held-out test data. Confidence is not a guaranteed probability of correctness.

## Cascade baseline
1. Calibrate low-cost model using calibration-only labels.
2. For each input, run the small model and accept if confidence exceeds a calibrated threshold.
3. Otherwise invoke stronger model if latency/memory budget permits, or abstain.
4. Tune threshold on validation-only data with predeclared objective and quality margin.
5. Compare against small-only, strong-only, fixed random-routing at equal fallback rates, and an always-run-both upper-cost control. Also compare with recent calibration-aware cascade work.
6. Calculate cold-start and warm-resident memory separately: total measured inference path includes tokenizer, both model calls on escalated inputs, policy overhead and postprocessing.

## Statistical plan
Use independent training seeds; report mean±SD and uncertainty intervals. Use paired per-example bootstrap intervals for test metric differences within a seed, and report run-to-run variation separately. Adjust for multiplicity where multiple primary hypotheses are tested; select primary endpoint in advance. Treat domain and hardware results as separate strata.

## Ablation study
No calibration; no perturbation-aware policy; fixed fallback fraction; confidence threshold only; alternate calibration method; alternative max sequence lengths. Avoid claims of novelty until the literature review is complete.

## Artifact gates
Stage A: reproducible code and synthetic smoke tests. Stage B: frozen datasets and baseline experiments. Stage C: verified transformer and cascade metrics. Stage D: manuscript figures/data audit. Stage E: three-author sign-off and DOI release. Each stage must have explicit evidence.

## Novelty warning
The September 2026 paper *Calibration-Aware Uncertainty Cascades for Efficient Heterogeneous Model Collaboration* (arXiv:2609.11446) already describes post-hoc calibrated cascades on language benchmarks. Do not claim calibrated cascades are new. The possible contribution must be narrowed to independently verifiable robustness/resource constraints or another demonstrably distinct method after full paper comparison.

## Predeclared pilot decision criteria

- **Primary outcome:** macro-F1 on the frozen held-out test partition.
- **Secondary cost outcome:** mean end-to-end batch-one latency and strong-model invocation rate.
- **Proposed non-inferiority margin:** adaptive macro-F1 no more than 0.01 absolute below strong-only macro-F1.
- **Proposed minimum coverage:** 95 percent of evaluated examples receive a label.
- **Calibration:** fit temperature and routing thresholds only on the designated calibration partition; no held-out test labels may be used for tuning.
- **Statistics:** paired bootstrap for test examples within one seed, independent-seed mean and confidence intervals, Holm correction for predeclared hypotheses.
- **Constraint rule:** report infeasibility without changing budgets after test evaluation.
- **Decision:** require the margin and coverage constraints, with cost reduction evaluated separately as the primary resource benefit.
- **Status:** these are proposed thresholds pending author approval before final test evaluation.

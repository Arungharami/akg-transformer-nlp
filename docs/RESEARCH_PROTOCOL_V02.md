# Protocol v0.2 — pilot and proposed confirmatory design

## Executed exploratory milestone
BANKING77 official training split, verified SHA-256. Remove normalized exact duplicates before splitting; no official test evaluation. Separate model-train, calibration, routing, and pilot partitions. Report actual row counts and source hash. The pilot is now exposed and MUST NOT be presented as a confirmatory test.

## Proposed confirmatory design — decision freeze required
- Primary task BANKING77; AG News and IMDb are generalization tasks, subject to dataset provenance and license verification.
- Start with DistilBERT and DeBERTa-v3-base; add modern/classical alternatives based on feasibility. Static reference chosen on validation evidence, not test labels.
- Primary endpoint: full-coverage macro F1 difference vs strong-only. Proposed margin 1 percentage point absolute, justify/approve before final test; require paired confidence interval lower bound greater than −0.01 (with training-seed variation reported). Secondary: measured mean/p95 latency, robustness and ECE/NLL/Brier, coverage/risk when abstaining.
- Five planned independent training seeds; document all failed or excluded runs, hardware and exact dependency/checkpoint versions.
- Separate training, calibration, router-fit, router-policy tuning, and official test. Split the routing partition again before fitting/tuning; no pilot/test labels in routing. Freeze model selection, thresholds, hardware budget and analysis before any final test run.
- Test near-duplicate contamination between official train and test by a predetermined rule; preserve official test, report contamination and sensitivity rather than quietly alter benchmark.
- For each clean or corrupted input, record stable IDs, paired transformations and actual achieved severity. Independent human label audit before interpreting robustness as label-preserving. Hold out at least one corruption type from router fitting.
- Keep full coverage primary; abstention is separate and compared at matched coverage.
- Cost: use exact live path timings (tokenization, policy, both models if escalation, calibration, loading); use memory budget for both resident models, distinguish warm and cold. Replay uses profiled predictions of cost; never mark it measured end-to-end.
- Compare confidence-only router, calibrated router, proposed net-gain-per-incremental-cost router, random matched fallback and static controls. Validate direction of net gain (including harmful escalation); compare equal-resource operating points.
- Predefine multiplicity handling and paired stratified bootstrap, seed-level reporting and noninferiority interpretation; decide number of hypothesis tests before using official test.
- If no policy is both noninferior and cheaper, report the negative finding. No post-hoc relaxed thresholds.

## Gate for manuscript
No final results or novelty claims now. Approve full protocol and literature review, run transformer models, execute original test evaluation once frozen and obtain three-author approvals. Author 2 and Author 3 remain unnamed.

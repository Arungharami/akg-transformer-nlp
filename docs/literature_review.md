# Scoping review and novelty screen — v0.2

Status: preliminary targeted search, not systematic or exhaustive. Sources checked 2026-12-29. Search strings included "DeeBERT FastBERT adaptive inference", "model cascades classification cost aware prediction routing", "calibration uncertainty cascades", "TextAttack", "CheckList", and "selective classification". Source links below are publisher/author records; CAUC claims are abstract-level and require full-text comparison.

| Study | Relevance | Consequence for TransformerBench |
|---|---|---|
| Guo et al. (2017), [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html) | Post-hoc temperature scaling | Calibration is a baseline, not novel. |
| Xin et al. (2020), [DeeBERT](https://aclanthology.org/2020.acl-main.204/) | Entropy-based early exits within an encoder | Compare adaptive computation; distinguish heterogeneous routing from internal exits. |
| Liu et al. (2020), [FastBERT](https://aclanthology.org/2020.acl-main.537/) | Self-distillation and adaptive inference depth | Strong related method; distinguish training modification from post-hoc routing. |
| Chen, Zaharia, Zou (2020), [FrugalML](https://proceedings.neurips.cc/paper/2020/hash/789ba2ae4d335e8a2ad283a3f7effced-Abstract.html) | Sequential predictor selection under budgets | Cost-conditioned cascade, learning strengths/weaknesses, and using first-stage scores are not novel by themselves. |
| Zhang et al. (2026), [Calibration-Aware Uncertainty Cascades](https://arxiv.org/abs/2609.11446) | Preprint describes calibration-aware cascades for heterogeneous models | Closest identified overlapping work; independently calibrated confidence and validation-tuned policies already exist. Must compare full text before novelty claim. |
| Guo et al. (2026), [Sample Margin-Aware Recalibration of Temperature Scaling](https://proceedings.mlr.press/v306/guo26s.html) | Sample-wise calibration with margin | Confidence margin and adaptive temperatures are prior work. |
| Morris et al. (2020), [TextAttack](https://aclanthology.org/2020.emnlp-demos.16/) | NLP adversarial testing framework | Distinguish stochastic typos from adversarial search and semantic constraints. |
| Ribeiro et al. (2020), [CheckList](https://aclanthology.org/2020.acl-main.442/) | Complement accuracy with behavioral tests | Explicit test behaviors and semantic audits needed. |
| Geifman and El-Yaniv (2017), [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500) | Reject option and risk–coverage | Separate full coverage from selective prediction, compare at equal coverage. |
| Casanueva et al. (2020), [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/) | BANKING77 benchmark | Cite and verify official train/test split. |

## Proposed distinction — test, do not assert
Compare net gain per unit incremental cost under controlled, audited corruptions and measured hardware budgets. Define gain = Pr(strong correct | observed features) − Pr(light correct | observed features), not merely low confidence. Check escalation harms on instances where the lightweight prediction was correct and fallback was wrong. The implemented Ridge gain proxy is exploratory and may overlap routing literature; no "first" claim.

Primary comparisons: best static lightweight; best static strong; random routing at matched validation fallback rate; raw and calibrated confidence cascades; matched-budget feature router; FrugalML/CAUC-like policies where feasible. Keep inference-cost replay separate from live measurements. Hold out a corruption family from router development to test transfer. Review full-text sources, search backward/forward citations and contemporary routing work before freezing contribution. This is not the requested 40–70-reference systematic review yet.

# What is already known?

This is a focused reading record, open to correction. It does not establish priority.

## Which model should decide?

[Jitkrittum et al.](https://papers.neurips.cc/paper_files/paper/2023/file/1f09e1ee5035a4c3fe38a5681cae5815-Paper-Conference.pdf) derive conditions for confidence deferral and investigate the information carried by downstream errors. If the second classifier succeeds selectively, the first model's uncertainty alone omits information. The difference of correctness indicators in this repository is closely related to this prior work. Decomposing that difference into correction and harm preserves its expectation. A claim that the objective itself is new would be unwarranted.

[FrugalML](https://arxiv.org/html/2006.07512) combines service choice and selective invocation under a budget. Its service charges motivate the accounting here, but a monetary price per query and a warm request time are different units. [ProxylessNAS](https://arxiv.org/abs/1812.00332) motivates measuring performance on target hardware. Optimizing a model architecture and selecting between fitted classifiers are distinct decisions.

## Where does early termination occur?

[DeeBERT](https://aclanthology.org/2020.acl-main.204/) adds internal exits. [FastBERT](https://aclanthology.org/2020.acl-main.537/) uses self-distillation to support adaptive depth. Those systems can reuse earlier computations. A sequential pair with independent tokenizers pays a second input cost, so an exit-layer count cannot serve as this study's latency estimate.

## Which uncertainties matter?

[Guo et al.](https://proceedings.mlr.press/v70/guo17a.html) motivate a temperature fitted on independent examples. Improved class confidence does not by itself validate the conditional probability of a correction. Evaluate these targets separately. [Bates et al.](https://arxiv.org/abs/2101.02703) study risk-controlling prediction sets. TAIF's empirical quantile imposes no population guarantee under shift. Abstention requires a separate coverage denominator and a downstream review policy.

## Outstanding comparisons

Full texts for Calibration-Aware Uncertainty Cascades (candidate identifier 2609.11446) and When Is It Worth Asking the Large Model? (candidate identifier 2612.21516) were unavailable in this review. Verify primary records, inspect evaluation protocols, identify released implementations and reproduce closest compatible methods before claiming novelty. Search by expected improvement, value of information, deferral, cascade regret, compute allocation and shift. Screen shared validation usage and cost definitions before comparing effect sizes. Full text was accessible for the cascade deferral and FrugalML papers. Other entries above are based on publication or abstract records.

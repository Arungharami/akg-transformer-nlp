# V3 · BANKING77 routing evidence

PR #2 was merged. Base 221b9a66432af539b5957c3a306fd9fd97821492 contained the v0.2 pilot and single-model trainer. The reproduction matched both original SHA-256 values exactly.

- Predictions 85e88b5fb88300d55d11a9d9ac425cc75bc13acacb9d5610cfe3ced622e8a405
- Partition manifest 4f59287353aad279b2a50440335f674a3bd4887baf5f8efe11ebb3b3fd269aad

## Exploratory extension

The original training partition supplies 6,499 fitting rows, 1,499 calibration rows, 500 stratified router-fit and 500 threshold-selection rows, and 1,001 previously exposed pilot examples. Seed 42. The official test partition remains unused. We compare word unigram multinomial NB with character 3–5 gram linear SVM. These differ from the earlier word-based LR and SVM pair.

Using only clean development data, fit a ridge model to the difference in correctness between fallback and initial classifier. Inputs are calibrated probability, margin, entropy, text and word lengths, punctuation, uppercase and repeated character frequencies. Compare with low confidence. Freeze the 75th percentile threshold independently per policy on clean tuning data. Cost here is one additional call. Neither policy enforces an elapsed-time budget. Matched-count random routing is a diagnostic averaged over 100 permutations per condition. It uses the observed call count and no labels for allocation.

| Nominal swap | NB F1 | SVM F1 | Confidence F1 | Gain F1 | Gain calls |
|---|---:|---:|---:|---:|---:|
| Clean |80.93|88.34|86.66|86.92|250|
|10%|80.55|87.38|86.54|86.25|262|
|20%|77.16|83.44|83.32|83.24|334|
|30%|71.78|79.97|79.45|79.38|380|

At 30% nominal severity, 31.24% of eligible words were edited. Paired 1,000-resample stratified example bootstrap intervals for gain minus confidence span zero in all four conditions. This is descriptive single-seed analysis. Clean gain minus fallback was −1.42 percentage points, 95% interval [−2.95, −0.16]. The proposed one-point margin was missed at the point estimate. No confirmatory inference or label-preservation claim.

On a shared AMD EPYC 9V74 CPU, numerical thread pools limited to one, 15 warmups per method, 1,001 interleaved batch-one clean calls per method, mean times were 0.759 ms SVM, 1.252 ms NB, 1.516 ms confidence and 1.838 ms gain. Timings include features, classifier, applicable calibration, policy and conditional fallback. SVM returns a label directly. Each timed prediction matched its offline decision. This model pair has an unfavorable first-stage cost. No evidence of latency savings. No GPU, peak memory or cold-start observations.

## Prior art

[Jitkrittum et al., NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html) already examine downstream errors and conditions for confidence-based deferral. [CAUC](https://arxiv.org/abs/2609.11446) investigates calibrated cascades. We make no novelty claim. Test whether unseen noise changes the rate of expensive calls enough to invalidate a clean-data operating budget. Compare hardware-specific feasible points and harmful reversals. Full-text comparison remains pending.

Data credit [PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets), CC BY 4.0, [Casanueva et al.](https://aclanthology.org/2020.nlp4convai-1.5/). See the v0.2 manifest for checksums.

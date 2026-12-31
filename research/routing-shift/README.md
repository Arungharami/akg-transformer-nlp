# Reproducing the routing experiments

Run from the repository root with Python 3.12. The tested versions are in environment.json. Obtain the train.csv file from [PolyAI BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data), credited to Casanueva et al. (2020), DOI 10.18653/v1/2020.nlp4convai-1.5, CC BY 4.0. No test file is needed. The loader verifies the SHA-256 in configs/banking77-pilot.json. Do not commit input files or private predictions.

```sh
python -m pip install -r requirements-figures.txt
R=research/routing-shift
mkdir -p results/local-reproduction
PYTHONPATH=. python "$R/extend.py" data/raw/banking77-train.csv results/local-reproduction
python "$R/summarize.py" results/local-reproduction
python "$R/check.py" results/local-reproduction
(cd "$R" && python figures.py)
```

Figure generation uses the committed tables. The check compares a fresh reproduction against them with numeric tolerance. The 48,000 budget rows cross 100 router partitions, 16 input sets, five gates and six allocation rules. The 25,600 crossed rows use 40 fitting samples, 40 tuning samples and the same 16 sets. Intermediate CSVs contain run-level summaries. They are generated locally. No example-level records are included.

- results.csv contains medians across router splits after averaging three edited draws within each split. Clean uses one draw. Q1 and Q3 summarize calls. Budget −1 indicates a frozen threshold. Other values specify exact batch allocations.
- paired.csv contains the median paired F1 difference between full and reduced policies. The screened column rescores predictions after filtering high-similarity cases. Calls are allocated before filtering.
- variation.csv gives the population standard deviation in calls and fractions of the centered sum of squares due to fit rows, tuning columns and the remainder. The resampling grid conditions on the original split 42. It does not characterize all possible training sets.
- reference.json contains clean counts and CPU timing from the original pilot. Follow docs/V4_EXPERIMENTAL_PROTOCOL.md for the underlying measurement. On a different machine, request times will differ.

The gain model predicts four outcomes. The reduced gate drops adjacent character repetition. The tree estimates signed change directly. Confidence and margin have no label-trained ranking parameters. Equal call counts require offline ranking and do not equate wall time. A static SVM was the best timed clean alternative in the reference experiment.

Software by Arun Kumar Gharami under MIT. The original data remain subject to their own terms. AI assistance is documented in docs/AUTHORSHIP.md. No official test or pretrained transformer evaluation was performed.

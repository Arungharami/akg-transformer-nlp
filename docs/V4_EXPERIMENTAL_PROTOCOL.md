# Internal pilot protocol

From the repository root, obtain the official PolyAI train.csv specified by configs/banking77-pilot.json, store as data/raw/banking77-train.csv and verify the pinned digest via the loader. Keep all row files private. Run on Linux.

```sh
python -m pip install -r requirements-figures.txt
python -m unittest discover -s tests
D=results/local-replication
F=data/raw/banking77-train.csv
python -m experiments.v4 --input "$F" --output "$D"
python -m experiments.audit_v4 "$D"
python -m experiments.matched_budget "$D"
python -m experiments.diagnostics_v4 "$F" "$D"
python -m experiments.figures_v4 "$D" "$D/figures"
```

Do not overwrite the original release. export_lab_v4 is an explicit maintainer operation that replaces the checked-in study aggregate. The matched and diagnostics aggregates are separately versioned. In lab/ use Node 22, npm install, npm run build and npx playwright install before npm test. Serve out/ over HTTP. The legacy viewer remains in website/index.html.

## Design

Fit models once on 6,499 rows. Temperature uses 1,499 separate examples. Split the 1,000 routing examples equally and stratify by class. Use the upper empirical quartile on tuning scores and include ties. Classifier probabilities yield confidence, entropy and margin. Additional predictors are logged text and word length, punctuation, uppercase and adjacent repetitions. Multinomial logistic regression models both correct, correction, harm and both wrong. Net expected accuracy change equals correction minus harm. This surrogate need not maximize macro F1.

Costs are milliseconds. For a sequential pair the estimated mean is E[A + gate + decision × B]. Use separately timed direct B per example for the conditional approximation. The break-even approximation assumes constant incremental B. Negative rates rule out savings within that model. The optional utility subtracts a weight times incremental milliseconds divided by the request budget. The weight is in accuracy units. Primary replay uses zero penalty. No additional charge for harm. Resource and abstention helpers are separate from the measured full-coverage router.

CPU timing includes vectorization through the returned class. Warm up on 15 inputs, permute input and method order within each scenario, compare online to replay and record per-request samples. Timings use one native library thread, two resident estimators, no network, warm batch one. Mean intervals assume independent requests and omit session variation. Conditions were timed separately. Peak RSS covers the process, including fitting and analysis. Never infer speed changes caused by corruption from these sessions.

Character swaps and case use eligible words. Typo, deletion, repetition and punctuation use ASCII alphabetic positions. Space removes whitespace runs. Drop and truncate remove nonspace tokens, with truncation proceeding from the end. Round within each example. Achieved severity is total edited units over total eligible units. Separately count inputs changed. Edits share seeds and examples across methods. These nine stressors have different denominators. Some destroy information.

Macro F1 intervals resample examples within class 1,000 times. Each displayed interval is marginal. Exact paired accuracy tests use a Bonferroni factor of six for the three comparisons at clean and swap30. The post hoc batch analysis holds masks fixed for interval estimation. Stable ties follow row order. Random routing uses one deterministic permutation. Split sensitivity varies router partitions only. The near-duplicate screen uses train-fitted character TF-IDF nearest similarity to flag possible overlap, without exclusions.

## Paired encoders

Run notebooks/TAIF_V4_MASTER.ipynb in a clean GPU environment. For a software check leave TRAIN false. For training pin the reviewed commit and enable TRAIN. Model revisions persist in manifests. Training uses FP32 and no scaler. Checkpoints every 100 batches plus epoch ends retain two validated generations. Recovery replays skipped batches using a dedicated epoch generator. Use a single writer per run and a filesystem supporting atomic rename. Test actual disconnects and memory limits on the target runtime. Static timing includes transfer, tokenization and inference. Paired routing uses offline clean and three swap conditions. Live transformer cascade timing remains outstanding.

## Scope

AG News and IMDb, other encoders, independent base seeds, expert review, external reproduction and production recommendations remain open. Optional train-only adapters in src/transformerbench/datasets.py require the datasets package and an independently verified revision and terms record. The Hub tags for fancyzhx/ag_news and stanfordnlp/imdb were unknown and other respectively. No rights clearance is inferred. Only synthetic fixture partitions were tested. Do not reuse the BANKING77 label mapping. No official evaluation is authorized by this protocol.

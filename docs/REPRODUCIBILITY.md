# Reproducibility

## Environment

Record Python, OS, CPU, RAM, PyTorch, CUDA, transformers, scikit-learn, precision and threads for every run.

## Seeds

Primary transformer comparisons should use five independent training seeds when resources permit. The pilot uses one seed for software validation.

## Splits

Preserve official test splits. Create immutable, hashed calibration/validation partitions without using test labels. Record exact dataset and checkpoint revisions.

## Synthetic data

The repository's synthetic baseline output is explicitly not scientific evidence.

## Reproduction levels

- **Software reproduced:** unit tests and smoke pipeline execute.
- **Experiment reproduced:** identical configuration and independent rerun agree within a documented tolerance.
- **Finding validated:** frozen held-out evidence plus statistical analysis.

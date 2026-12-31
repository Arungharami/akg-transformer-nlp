# Research Gap — Working Assessment

## Existing areas

- Transformer encoders achieve strong text classification performance.
- Efficient encoders and early-exit architectures reduce compute in many conditions.
- Temperature scaling and related methods improve probability calibration.
- Confidence cascades and recent calibration-aware cascades can reduce strong-model calls.
- Robustness toolkits permit controlled text perturbations.

## Unresolved research gap

This project does not assume that calibrated cascades are novel. Its defensible gap is whether a *joint robustness-aware and resource-constrained* routing rule provides measurable value beyond a calibrated-confidence cascade under predeclared budgets and controlled corruption.

The result must show:

1. whether inexpensive robustness features add routing value;
2. whether the complete framework retains a predefined quality margin;
3. whether cost reduction is maintained across hardware and datasets;
4. whether simpler calibrated cascades perform equally well.

If ablations show no benefit, the project should be repositioned as a reproducible evaluation rather than an adaptive framework with demonstrated superiority.

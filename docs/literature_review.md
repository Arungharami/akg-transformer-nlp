# Literature Review — Working Draft

**Status:** Planned/ongoing. Claims below are a verified inventory of themes, not a completed 40–70-source systematic review.

## 1. Transformer text classification

Vaswani et al. introduced the Transformer attention architecture. Devlin et al. introduced BERT and demonstrated the effectiveness of bidirectional pretraining for transfer learning. Later encoders such as RoBERTa, ALBERT and DeBERTa improved optimization, parameterization or disentangled attention. ModernBERT provides newer encoder training for longer contexts and document retrieval/classification. These families establish the accuracy baseline but do not by themselves address deployment cost or corruption.

## 2. Efficient encoders

DistilBERT uses knowledge distillation for a smaller BERT. MobileBERT is designed for efficient mobile deployment. TinyBERT applies distillation to both task-agnostic and task-specific stages. Such models provide candidate lightweight inference nodes, but parameter count alone is not sufficient evidence of latency or memory advantage.

## 3. Adaptive inference and cascades

DeeBERT and FastBERT investigate early exits and dynamic inference. Confidence-based cascades trade escalation cost for accuracy or selective risk. Trained routers can adapt to a fixed model pool, while calibration-aware cascades seek a shared confidence interpretation across heterogeneous models.

## 4. Calibration and selective classification

Guo et al. identified miscalibration in modern neural networks and established temperature scaling as a standard post-hoc method. ECE, NLL and Brier score remain useful but binning choices and test-example dependence require explicit reporting. Selective classification reports risk at coverage levels and is distinct from standard hard classification accuracy.

## 5. Robustness

TextAttack and CheckList provide attack and behavioral testing tools. Random character/word/formatting perturbations measure robustness but do not constitute adversarial attacks unless they meet attack constraints and optimization criteria. Label-preservation and modification-rate audits are necessary.

## 6. 2026 calibration-aware cascade preprint

arXiv:2609.11446, “Calibration-Aware Uncertainty Cascades for Efficient Heterogeneous Model Collaboration,” was submitted 10 September 2026. It proposes independent calibration and validation-selected policies across models/budgets. This record is verified from the arXiv abstract and is under review, not peer-reviewed publication. It overlaps materially with calibrated-confidence cascading and is a required comparator/novelty reference.

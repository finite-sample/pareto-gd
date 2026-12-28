# (Don't) Forget About It: Forgetting-Penalized Supervised Learning

## Summary

**Problem**: When ML models are retrained, they sometimes start misclassifying examples they previously got right. This "model regression" is costly in production systems where consistency matters.

**Solutions**: We compare six methods for preventing regression:
- *Penalty-based*: add loss terms that discourage forgetting (confidence drop, fixed anchor, selective distillation)
- *Constraint-based*: target a validation flip rate during or after training (projected gradient descent, BCWI)
- *Baseline*: standard training with no regression prevention

**Finding**  All six updates reach at least baseline accuracy minus one percentage point on the same 98 dataset–model pairs. On those pairs the median negative flip rate (NFR) is 0.0057 for projected GD, 0.0083 for BCWI and 0.0106 for Fixed Anchor. Keeping the incumbent already meets this accuracy floor on 34 of the 98 pairs with zero negative flips. On the 62 pairs where an update is required, the medians are 0.0073, 0.0110 and 0.0109, respectively. The remaining two pairs lack enough information to tell whether an update is required.

## Results (81 datasets × 2 models)

NFR is the fraction of incumbent-correct test cases the candidate gets wrong. We average each setting across ten repetitions, separately for each dataset and model. The [matched comparison](tabs/matched_accuracy.tex) takes each method’s lowest NFR among settings meeting the floor. The baseline is a newly trained model. The incumbent is the old model.

| Method | Eligible pairs | Median NFR | All 98 common pairs | 62 requiring an update |
| :--- | ---: | ---: | ---: | ---: |
| Projected GD | 120/162 | 0.0084 | 0.0057 | 0.0073 |
| BCWI | 105/162 | 0.0085 | 0.0083 | 0.0110 |
| Fixed Anchor | 156/162 | 0.0217 | 0.0106 | 0.0109 |
| Selective Distill | 154/162 | 0.0226 | 0.0125 | 0.0139 |
| Confidence Drop | 156/162 | 0.0273 | 0.0123 | 0.0123 |
| Baseline (ERM) | 162/162 | 0.0380 | 0.0154 | 0.0149 |

Across all 162 pairs, the incumbent meets the floor on 34 and falls short on 126. We recover its accuracy from each split’s candidate accuracy and the fractions of correct and incorrect cases that switched status. Eleven splits on two pairs have perfect candidates at every setting. Their scores leave the old accuracy unknown. The analysis bounds those split accuracies between zero and one and writes the results to `incumbent_accuracy.csv`.

At a target of zero, projected GD achieves zero test NFR in 513 of 1,620 runs (31.7%), and BCWI in 589 (36.4%). Of these, 138 projected GD runs and 332 BCWI runs corrected no incumbent errors. Zero negative flips alone cannot establish that an update helped.

The comparison uses test outcomes to select among seven settings per constraint method and six per penalty. It measures attainable performance in this sweep. Projected GD also starts from incumbent weights and trains for 100 epochs. Other candidates start from random weights and train for 50 epochs.

Projected GD appears on the [Pareto frontier](tabs/pareto_frontier.tex) most often (143/162 pairs, 88%). A method qualifies if at least one setting is undominated on accuracy and NFR. Fixed Anchor most often improves both metrics over baseline (95/162 pairs). The [summary](tabs/summary.tex) gives relative NFR reductions where baseline NFR is positive (154 pairs) and accuracy changes in percentage points across all 162 pairs. Ties share average ranks and each first-place tie counts as a win.

## Methods

### Penalty-Based

**1. Baseline (Standard ERM)**
Standard empirical risk minimization with no explicit mechanism to prevent forgetting.

**2. Confidence Drop Penalty**
Penalizes any per-example loss increase vs the previous epoch. Implements a "do no harm" principle but uses epoch-local comparisons, limiting its effectiveness.

**3. Fixed Anchor Penalty**
Uses incumbent model's loss as anchor on a held-out set. Penalizes when candidate loss exceeds incumbent loss: `max(0, ℓ_candidate(x) - ℓ_incumbent(x))`.

**4. Selective Distillation**
Distills candidate model to match incumbent's predictions (soft targets) on an anchor set where the incumbent was correct.

### Constraint-Based

**5. Projected Gradient Descent**
Train with ERM. If validation NFR exceeds ε after an epoch, move toward the incumbent by bisection until the constraint holds. This searches along one line and need not give the nearest feasible model. For neural networks it can skip a feasible interval.

**6. Backwards Compatible Weight Interpolation (BCWI)**
Post-hoc approach: train candidate freely via ERM, then find interpolation weight α such that `θ = α·θ_incumbent + (1-α)·θ_candidate` has the highest validation accuracy among the 101 grid points satisfying the target plus a tolerance of 0.001.

---

## Why Regression Matters

Model regression has real dollar costs. Consider a customer service operation:

**Setup**:
- 100,000 requests processed annually
- ML model triages requests, with human review for errors
- Cost per error of $50 (specialist time and correction overhead)
- An additional $50 per newly wrong prediction for rework on previously resolved cases
- Incumbent model accuracy: 85%

**The Problem**: You train a new model with 87% accuracy—but it misclassifies 5% of examples the incumbent got right (NFR = 5%).

| Model | Accuracy | NFR | Errors | Additional Rework Cost | Total Annual Cost |
|-------|----------|-----|--------|-----------------|-------------------|
| Incumbent | 85.0% | 0% | 15,000 | $0 | **$750,000** |
| Candidate (raw) | 87.0% | 5% | 13,000 | $212,500 | **$862,500** |
| Candidate + Projected GD | 86.5% | 0.5% | 13,500 | $21,250 | **$696,250** |

The raw candidate makes 2,000 fewer errors, saving $100,000. Its 4,250 newly wrong predictions are already among its 13,000 errors. Only the assumed extra rework adds $212,500. Without it the candidate costs $650,000 annually. With it, the projected GD example saves $166,250 relative to the raw candidate. These are hypothetical costs and rates.

### Break-Even Analysis

At what NFR does accuracy improvement become worthless?

```
Break-even NFR = (accuracy_gain × total_examples) / incumbent_correct
              = (0.02 × 100,000) / 85,000
              = 2.35%
```

This threshold assumes a two-point accuracy gain and equal error and rework costs. It changes when either assumption changes.

---

## Quick Start

### Prerequisites

```bash
pip install numpy pandas scikit-learn matplotlib torch scipy openml pytest
```

### Run a Quick Test

```bash
python3 scripts/run_experiments.py --datasets diabetes --n-splits 1 --model mlp
```

### Reproduce the manuscript

The manuscript and table tests require LaTeX with `latexmk`, `pdflatex`, `booktabs` and `graphicx`.

```bash
python3 scripts/analyze.py tabs/mlp/results.csv tabs/logreg/results.csv --paper
(cd ms && latexmk -pdf forget.tex)
python3 -m pytest -m "not network"
```

The two files contain aggregate evaluation scores. OpenML ID 1049 was assigned to two names, so each file repeats 330 pc4 records. The analysis removes exact duplicates, rejects conflicting records, and checks that every pair has every split and setting. There are 53,460 distinct evaluations (81 datasets × 2 models × 10 repetitions × 33 settings). The separate 32-dataset pilot under `tabs/cc18_results/` uses different fits.

The archive contains 59 datasets from OpenML-CC18 and 22 others. ID 50 is tic-tac-toe. The corrected registry also includes ID 993 for kdd_ipums_la_97-small, which was absent from the original run. The historical `--cc18-all` flag now runs the full 82-dataset registry. Use separate output directories when retraining.

```bash
python3 scripts/run_experiments.py --cc18-all --n-splits 10 --model mlp --outdir output/mlp
python3 scripts/run_experiments.py --cc18-all --n-splits 10 --model logreg --outdir output/logreg
```

## Repository Structure

```
pareto-gd/
├── README.md
├── ms/                     # Manuscript
│   ├── forget.tex
│   ├── forget.bib
│   └── forget.pdf
├── scripts/                # Python scripts
│   ├── run_experiments.py          # Main benchmark runner
│   ├── analyze.py                  # Results analysis and table generation
│   ├── datasets.py                 # Dataset loading (OpenML)
│   ├── models.py                   # MLP and training utilities
│   ├── training.py                 # Binary classification methods
│   ├── training_multiclass.py      # Multiclass methods
│   └── metrics.py                  # NFR, PFR, accuracy metrics
├── tabs/                   # Output tables (CSV, LaTeX)
└── figs/                   # Output figures (PDF)
```

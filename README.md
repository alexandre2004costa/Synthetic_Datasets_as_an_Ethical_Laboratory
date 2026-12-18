# Synthetic Datasets as an Ethical Laboratory

Injecting controlled bias into synthetic data to see how it affects a model's fairness, explainability and robustness.

<p align="center">
  <img src="docs/media/hero.gif" alt="Animated line charts: as the bias level rises from 0 to 1, representation bias raises the unfairness score most, while interaction proxy bias and measurement bias on R lower explainability and robustness" width="800">
</p>

## About

Individual project for the **Artificial Intelligence and Society** course (FEUP/FCUP), developed between November 2025 and January 2026. The full write-up is in the [paper](Paper.pdf).

In real data, different biases are mixed together and hard to observe. Synthetic data makes it possible to add one bias at a time, choose its strength, and measure what changes. This project does that with the [`biasondemand`](https://pypi.org/project/biasondemand/) generator and audits the resulting models on three pillars of trustworthy AI.

## How it works

1. **Generate:** 10 suites of datasets, each varying one bias parameter in steps of 0.1 while the other parameters stay fixed.
2. **Evaluate:** train a model on each of the 108 biased-suite datasets and score its fairness, explainability and robustness.
3. **Compare:** plot every metric against the bias level, per condition and across all conditions.

<p align="center">
  <img src="docs/media/diagrams/causal-model.png" alt="Causal model: the sensitive attribute A can influence the proxy P, resource R, performance Q and outcome Y" width="620">
</p>

| Suite | What changes |
|---|---|
| Historical bias on R, Q or Y (3 suites) | The sensitive attribute A shifts the resource, the performance feature or the outcome |
| Interaction proxy bias | The effect of R on the outcome depends on the group |
| Measurement bias on R | The model sees a noisy, group-dependent proxy P instead of R |
| Measurement bias on Y, linear and non-linear (2 suites) | The outcome is recorded with a group-dependent error |
| Representation bias | Group A=1 is undersampled according to R |
| Undersampling | Group A=1 is undersampled at random |
| Label noise | Random noise is added to the outcome |

## Results

Overall scores at the highest bias level of each suite, as reported in the paper:

| Condition | Unfairness ↓ | Explainability ↑ | Robustness ↑ |
|---|---:|---:|---:|
| Representation bias* | **0.507** | 0.977 | 0.986 |
| Interaction proxy bias | 0.309 | 0.931 | **0.865** |
| Measurement bias on R | 0.125 | **0.926** | 0.889 |
| Label noise | 0.009 | 0.938 | 0.941 |

<sub>* Highest level is 0.9. Bold marks the worst value in each column. Without added bias, the scores are about 0.01, 0.98 and 0.985.</sub>

- **The pillars fail independently.** Representation bias is the worst case for fairness, yet robustness barely moves.
- **Interaction proxy bias hurts all three pillars**, and robustness falls steadily as it grows.
- **Measurement bias on R acts immediately.** Explainability and robustness drop at the first level (0.1) and then stay nearly flat.

## Gallery

<table>
  <tr>
    <td width="50%"><img src="docs/media/screenshots/01-fairness-comparison.png" alt="Key fairness metrics across all bias conditions"><br><sub>Fairness across all conditions</sub></td>
    <td width="50%"><img src="docs/media/screenshots/04-fairness-representation-bias.png" alt="Eight fairness metrics under representation bias"><br><sub>Eight fairness metrics under representation bias</sub></td>
  </tr>
  <tr>
    <td><img src="docs/media/screenshots/02-explainability-comparison.png" alt="Explainability metrics across all bias conditions"><br><sub>Explainability across all conditions</sub></td>
    <td><img src="docs/media/screenshots/06-explainability-measurement-bias-r.png" alt="Explainability metrics under measurement bias on R"><br><sub>Explainability under measurement bias on R</sub></td>
  </tr>
  <tr>
    <td><img src="docs/media/screenshots/03-robustness-comparison.png" alt="Robustness metrics across all bias conditions"><br><sub>Robustness across all conditions</sub></td>
    <td><img src="docs/media/screenshots/05-robustness-interaction-proxy.png" alt="Robustness metrics under interaction proxy bias"><br><sub>Robustness under interaction proxy bias</sub></td>
  </tr>
</table>

## Tech stack and technical highlights

**Python**, **scikit-learn**, **SHAP**, **biasondemand**, **pandas**, **NumPy**, **Matplotlib**, **Seaborn**, **Jupyter**

| Pillar | Model | Composite score |
|---|---|---|
| Fairness | Logistic regression | Weighted deviation of 8 group metrics from their ideal values, including disparate impact, statistical parity and equalized odds |
| Explainability | Logistic regression + SHAP | 40% clarity, 35% distinctiveness, 25% coverage. A simplified approximation of the Degree of Explainability (DoX) framework |
| Robustness | Random forest | 40% stability under small noise, 30% accuracy kept under larger noise, 30% calibration (1 − ECE) |

The sensitive attribute is removed before training and used only to compare groups. The metric definitions and weights are explained in [`explanations/`](explanations).

## Project structure

<p align="center">
  <img src="docs/media/diagrams/pipeline.png" alt="Pipeline: generate.py creates the datasets, three training scripts evaluate them, and three notebooks plot the results" width="760">
</p>

```
├── generate.py              # creates the datasets
├── fairness_train.py        # fairness evaluation
├── explanation_train.py     # explainability evaluation
├── robustness_train.py      # robustness evaluation
├── metrics_calculators/     # metric implementations
├── graphs/                  # notebooks with all figures
├── explanations/            # notes on data generation and metrics
├── run.sh                   # runs the whole pipeline
└── Paper.pdf
```

## Build and run

Tested on macOS with Python 3.12.

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
bash run.sh
```

This writes to `datasets/` and `results/`, which are not tracked by git. Each script can also be run on its own after `python generate.py`.

The notebooks in `graphs/` already contain their figures. To regenerate them, run the pipeline first, then:

```bash
pip install notebook
jupyter notebook graphs/
```

Robustness scores vary slightly between runs because the added noise is not seeded.

## Credits

Designed, implemented and written by **Alexandre Costa**.

Builds on the BiasOnDemand generator and on the DoX framework by Sovrano and Vitali. All references are in the paper.

## Links

- [Paper (PDF)](Paper.pdf)
- Notes: [data generation](explanations/biasOnDemand.md), [fairness](explanations/fairness.md), [explainability](explanations/explanation.md), [robustness](explanations/robustness.md)

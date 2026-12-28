<p align="center">
  <img src="docs/banner.webp" alt="Credit Risk Prediction: ROC-AUC 0.945 on unseen loans, six models compared, SHAP reasons for every score" width="100%">
</p>

<h1 align="center">Credit risk prediction</h1>

<p align="center">
  Estimates how likely a loan is to default, sorts applicants into three risk bands and shows what moved each estimate.<br>Built during the Machine Learning Engineer track of the Digital Egypt Pioneers Initiative (DEPI).
</p>

<p align="center">
  <a href="https://github.com/abdallah-XD/credit-risk-prediction/actions/workflows/tests.yml"><img src="https://github.com/abdallah-XD/credit-risk-prediction/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/XGBoost-1F6FB2" alt="XGBoost">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Licence-MIT-6E7781" alt="MIT licence">
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#what-changed-since-the-first-version">What changed</a> ·
  <a href="#run-it">Run it</a> ·
  <a href="#data-and-limits">Data and limits</a>
</p>

![Demo page with an estimate and the reasons behind it](reports/figures/demo.png)

## Results

The chosen model is XGBoost. On 6,482 loans it had never seen it reaches a **ROC-AUC of 0.945**
and a PR-AUC of 0.899, where a random guess would score 0.500 and 0.219.

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test precision | Test recall |
|---|---|---|---|---|---|
| **XGBoost** | 0.940 ± 0.003 | 0.891 ± 0.004 | 0.945 | 97.7% | 73.6% |
| LightGBM | 0.940 ± 0.002 | 0.891 ± 0.003 | 0.944 | 97.9% | 73.3% |
| Random Forest | 0.924 ± 0.003 | 0.872 ± 0.004 | 0.928 | 97.0% | 72.0% |
| Decision Tree | 0.901 ± 0.002 | 0.829 ± 0.002 | 0.906 | 97.3% | 65.4% |
| SVM (RBF) | 0.897 ± 0.003 | 0.836 ± 0.004 | 0.898 | 92.5% | 65.9% |
| Logistic Regression | 0.872 ± 0.005 | 0.724 ± 0.017 | 0.872 | 73.3% | 54.0% |

CV is 5-fold cross-validation on the training rows. The model is chosen there, and the test set
is read once at the end. XGBoost and LightGBM are too close to call a real winner.

### What the risk bands mean

![Share of real defaults in each band](reports/figures/risk_bands.png)

At 50% and above, almost every flagged loan did default, but the model still misses about one
default in four. The Medium band starts at 20% and brings the share caught to 82%. The
remaining 18% of defaults look safe to the model, so a "Low" result is not a guarantee.

![Precision and recall for every threshold](reports/figures/precision_recall.png)

### What it relies on

![Inputs ranked by how much the model needs them](reports/figures/feature_importance.png)

The loan grade and interest rate are set by the lender after a first look at the applicant, so
part of the score repeats the lender's own opinion. Trained without them, the model drops to a
ROC-AUC of 0.900 and catches 53.2% of defaults. That is the fairer number for a lender who
wants to score people before pricing the loan.

## How it works

```mermaid
flowchart TB
  A[Raw application] --> B[CreditFeatures<br>19 features, learned from<br>training rows only]
  B --> C[XGBoost]
  C --> D[Probability]
  C --> E[SHAP effect<br>of each input]
  D --> F[Low, Medium<br>or High band]
```

## What changed since the first version

The [first notebook](notebooks/01_analysis_and_first_models.ipynb) has the full analysis and
plots. Turning it into a package fixed three things:

- **Data leakage.** Outlier caps and missing-value medians were worked out on all rows before
  the split. Now `CreditFeatures` learns them inside the pipeline, from training rows only. The
  ROC-AUC hardly moved (0.9452 to 0.9450), so the first result was not inflated by it.
- **Real cross-validation.** Every model now has five scores and a spread, not one lucky split.
- **One path for training and serving.** The saved pipeline takes a raw application, so the
  service can't prepare the data differently from training.

## Run it

Python 3.11 or newer.

```bash
pip install -r requirements.txt
python -m credit_risk.train                 # about a minute, writes models/ and reports/
uvicorn credit_risk.api:app                 # open http://127.0.0.1:8000
```

The service has one main endpoint, `POST /assess`, documented at `/docs`. It answers with the
probability, the band and the SHAP effect of each input.

```bash
pip install -r requirements-dev.txt
pytest
```

## How it is organised

| File | Job |
|---|---|
| `credit_risk/data.py` | Loads the loans, drops repeated and impossible rows, splits them |
| `credit_risk/features.py` | Turns a raw application into 19 features |
| `credit_risk/models.py` | The six models |
| `credit_risk/train.py` | Compares them and writes `reports/metrics.json` and the figures |
| `credit_risk/scoring.py` | Checks one application, scores it and explains the score |
| `credit_risk/api.py` | FastAPI service and demo page |

## Data and limits

The data is the [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)
from Kaggle (CC0): 32,581 loans, of which 32,409 remain after removing 165 repeated and 7
impossible rows. 21.9% of them defaulted.

- Its author describes it as **simulated** credit bureau data. These results say nothing about a real bank's
  customers.
- It has no dates, so the model could not be tested on later loans than it was trained on.
- It uses age, which many countries restrict in lending. A real system would need a legal and
  fairness review first.

## Author

Abdallah El-Mallah, [github.com/abdallah-XD](https://github.com/abdallah-XD)

Code under the [MIT licence](LICENSE).

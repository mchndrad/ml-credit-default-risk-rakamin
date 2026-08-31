# 📊 Credit Default Risk Prediction - Rakamin x ID/X Partners

Binary classification project to predict whether a loan borrower will default (`Charged Off`) or fully repay (`Fully Paid`), trained on 205,000+ loans from LendingClub (2007–2014). The goal is to flag high-risk borrowers before approval and reduce losses from bad loans.

> **Project source:** Virtual Internship at ID/X Partners × Rakamin Academy (Oct–Nov 2025)

---

## 🎬 Highlights

| Metric | Best Model (Logistic Regression) |
|---|---|
| **Recall (default class)** | **65.97%** |
| **ROC-AUC** | **70.40%** |
| F1-score | 0.4071 |
| Accuracy | 64.49% |

Logistic Regression was chosen over Random Forest and Decision Tree, not because it has the highest accuracy, but because it delivers the **highest recall on the default class** with nearly **zero overfitting** (train-test AUC gap of just 0.13%). In credit risk, missing a bad borrower costs 3–5× more than rejecting a good one, so recall is the metric that matters.

![Model Performance Comparison](images/model_comparison.png)

---

## 🔧 Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.10+ |
| Core Libraries | pandas, NumPy |
| Modeling | scikit-learn (Logistic Regression, Decision Tree, Random Forest) |
| Visualization | matplotlib, seaborn, missingno |
| Environment | Jupyter Notebook |

---

## 📂 Project Structure

```
ml-credit-default-risk/
├── notebook/
│   └── credit_default_risk_prediction.ipynb
├── images/
│   ├── model_comparison.png
│   ├── roc_curve_comparison.png
│   ├── confusion_matrix_best_model.png
│   ├── feature_importance_logistic_regression.png
│   ├── overfitting_check.png
│   ├── class_distribution.png
│   └── feature_correlation.png
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📋 Workflow

1. **Data Preprocessing** -> Load 450K+ raw loans from LendingClub, filter to completed loans only (Fully Paid / Charged Off → 205,521 records)
2. **Data Cleaning** —> Drop post-loan columns (data leakage), columns with >50% missing, fix string-to-numeric conversions, impute missing values (median/mode), clip income outliers at 99th percentile
3. **EDA** —> Check target imbalance (~18.5% default rate), correlation heatmap, feature distributions per class
4. **Feature Engineering** —> Select 11 numerical + 6 categorical features, one-hot encode → 52 features total
5. **Modeling** —> Train Logistic Regression, Decision Tree, Random Forest — all with `class_weight='balanced'`
6. **Evaluation** —> Compare across accuracy, precision, recall, F1, ROC-AUC; check overfitting with train-test AUC gap

---

## 📈 Model Performance

Evaluated on 51,381 loans (25% test set, stratified split):

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** ⭐ | 0.6449 | 0.2944 | **0.6597** | **0.4071** | 0.7040 |
| Random Forest | 0.6681 | 0.3038 | 0.6161 | 0.4069 | **0.7055** |
| Decision Tree | 0.6211 | 0.2693 | 0.6132 | 0.3743 | 0.6621 |

### Why Logistic Regression over Random Forest?

Random Forest has a marginally higher AUC (0.7055 vs 0.7040), but Logistic Regression wins on three fronts that matter more in production:

1. **Highest recall (65.97%)** — catches the most defaults, which is the primary business objective
2. **Near-zero overfitting** — train-test AUC gap is 0.13% vs Random Forest's 3.02%
3. **Interpretable** — coefficients map directly to risk factors that credit analysts can act on

![Overfitting Check](images/overfitting_check.png)

### ROC Curve Comparison

![ROC Curve](images/roc_curve_comparison.png)

### Confusion Matrix — Best Model

![Confusion Matrix](images/confusion_matrix_best_model.png)

Out of 9,495 actual defaults in the test set, the model correctly flagged **6,264 (66.0%)** and missed 3,231. On the fully-paid side, 15,013 loans were incorrectly flagged — a trade-off the credit team can tune via the decision threshold.

### Feature Importance (Logistic Regression Coefficients)

![Feature Importance](images/feature_importance_logistic_regression.png)

Top risk drivers (positive coefficients → higher default probability):
- `purpose_small_business` — strongest single risk factor
- `term_60 months` — longer loans carry more risk
- `int_rate` — higher interest rate tracks with higher default
- `grade_C/D/E` — progressive risk increase from lower grades

Protective factors (negative coefficients):
- `purpose_credit_card`, `purpose_car`, `purpose_wedding` — safer loan purposes
- `home_ownership_MORTGAGE` — homeowners with mortgages default less
- `annual_inc` — higher income reduces default probability

---

## 🔍 Key Findings

**1. The dataset is imbalanced (~18.5% default rate).** Without `class_weight='balanced'`, all models would just predict "fully paid" and get ~82% accuracy while catching zero defaults. Balancing is not optional here — it's required to make the model operationally useful.

![Class Distribution](images/class_distribution.png)

**2. Precision is inherently low at ~70% AUC.** This is expected and well-documented in credit scoring literature. The ROC-AUC of 0.70 means the model's discriminative ability is moderate — enough to be useful as a first-pass screen but not as a standalone decision maker. Manual review for borderline cases is essential.

**3. Random Forest overfits more than Logistic Regression.** The 3% train-test AUC gap in Random Forest (0.7357 train vs 0.7055 test) suggests it's memorizing noise. Logistic Regression's gap is just 0.13%, meaning it generalizes much better to unseen data.

**4. The signal is mostly linear.** LR and RF achieve nearly identical AUC (0.7040 vs 0.7055), which means adding tree-based non-linearity doesn't meaningfully help. The features have a roughly linear relationship with default risk — good news for interpretability.

**5. `int_rate` is a partially leaky feature.** LendingClub sets interest rates *based on* their own risk assessment, so its high predictive power partly reflects their internal model rather than an independent signal. This is important context when explaining the model to stakeholders.

---

## 💡 Business Recommendations

- **Deploy Logistic Regression as primary screening** with a tuned threshold. Route borderline cases (predicted probability between 0.3–0.5) to manual review.
- **Add stricter requirements for `60 months × small_business`** — this combination consistently shows the highest default coefficient. Consider repricing, requiring collateral, or capping loan amounts.
- **Don't rely on accuracy as the success metric.** Track recall and precision at the operating threshold separately, and report both to stakeholders.
- **Recalibrate quarterly.** Borrower behavior shifts over time. Monitor the model's predicted probability distribution monthly and recalibrate when drift is detected.

---

## 🚀 Getting Started

```bash
# Clone the repo
git clone https://github.com/mchndrad/ml-credit-default-risk.git
cd ml-credit-default-risk

# Install dependencies
pip install -r requirements.txt

# Place the dataset (loan_data_2007_2014.xlsx) in the project root
# Dataset available from LendingClub / Kaggle

# Run the notebook
jupyter notebook notebook/credit_default_risk_prediction.ipynb
```

> **Note:** The raw dataset is not included in this repo due to size (~73MB). You can download it from Kaggle under "LendingClub Loan Data 2007-2014".

---

## 👤 About Me

**Muhamad Chandra Darmawan**
Informatics Student at Universitas Gunadarma (GPA 3.70)
Data Scientist & ML Engineer

- 🐙 GitHub: [@mchndrad](https://github.com/mchndrad)
- 💼 LinkedIn: [muhamadchandra9](https://www.linkedin.com/in/muhamadchandra9)
- 📧 Email: muhamadchandra.d19@gmail.com

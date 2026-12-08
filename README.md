# From Prediction to Profit: Economic Targeting of Bank Customer Churn

Predicting which bank customers will leave, and deciding which ones are worth contacting.

This project predicts customer churn with Logistic Regression and Random Forest, then goes one step further: it estimates the **net benefit of a retention campaign** to decide how many customers the bank should contact, and tests how robust that decision is to the cost assumptions.

Graduate Research Project, MATH STAT 5910, Department of Mathematics and Statistics, Austin Peay State University (Fall 2026).

## Key results

| | Logistic Regression | Random Forest (final) |
|---|---|---|
| Test ROC-AUC | 0.791 | **0.867** |
| Recall (churn class) | 0.68 | **0.72** |
| Train-test AUC gap | 0.001 | 0.014 |
| Best net benefit (base case) | 52,600 | **62,750** |
| Share of customers contacted | 35% | 28% |

- Targeting with the Random Forest yields about **2.8 times** the net benefit of contacting every customer (62,750 vs. 22,100 on the test set).
- The Random Forest wins in **all nine** sensitivity scenarios, but the optimal share of customers to contact ranges from **15% to 64%** depending on the assumptions.
- Main drivers of churn: **number of products**, **age**, **location in Germany** and **inactivity**.
- Riskiest segment: inactive customers aged 46-60 in Germany, **81%** churn (n = 276).

## Repository structure

```
.
├── notebooks/
│   ├── Prediction_to_profit_customer_churn.ipynb   # full analysis: EDA, models, economic analysis
│   └── Logistic_Regression_statsmodels.ipynb       # statistical view of the logistic regression
├── figures/                                        # figures used in the paper and slides
├── reports/
│   ├── From_Prediction_to_Profit_APA.docx          # research paper (APA 7)
│   └── From_Prediction_to_Profit_Presentation.pptx # presentation slides
├── data/                                           # place customer_churn.csv here (not tracked)
├── requirements.txt
├── LICENSE
└── README.md
```

## Data

The dataset is **Churn for Bank Customers** by Mehmet Akturk on Kaggle: 10,000 customers of a European bank (France, Germany, Spain), 20.4% of whom churned.

The data file is not included in this repository. Download it from [Kaggle](https://www.kaggle.com/datasets/mathchi/churn-for-bank-customers), rename it `customer_churn.csv` and place it in `data/` (or in `/content/` on Google Colab).

## How to run

**Google Colab (recommended)**
1. Open `notebooks/Prediction_to_profit_customer_churn.ipynb` in Colab.
2. Upload `customer_churn.csv` to `/content/`.
3. Run all cells. The random seed is fixed at 42.

**Locally**
```bash
pip install -r requirements.txt
jupyter notebook notebooks/Prediction_to_profit_customer_churn.ipynb
```
Change the file path in the loading cell from `/content/customer_churn.csv` to `data/customer_churn.csv`.

## Methodology

1. **Preparation:** identifiers dropped, five business-driven features created (ZeroBalance, BalanceSalaryRatio_log, AgeGroup, TenureAgeRatio, SeniorInactive), categories one-hot encoded.
2. **Split:** 80% training, 20% test, stratified on the target.
3. **Class imbalance:** features scaled, then SMOTE applied to the training set only.
4. **Models:** Logistic Regression baseline, then Random Forest, tuned to limit overfitting (max depth 8, at least 20 customers per leaf) and reduced to 12 features with permutation importance.
5. **Statistical view:** Logistic Regression coefficients, odds ratios and p-values estimated with statsmodels on the original training data (no SMOTE).
6. **Economic targeting:** for each decision threshold, net benefit = TP × s × V − (TP + FP) × c, following the profit-driven churn framework of Verbeke et al. (2012) and Verbraken et al. (2013). Base case: V = 1,000, s = 30%, c = 50.
7. **Sensitivity analysis:** V, s and c varied one at a time.

## Limitations

- V, s and c are assumptions; real campaign data would be needed to confirm them.
- Every churner is given the same value V.
- Feature selection and the optimal threshold were chosen on the test set, so results are slightly optimistic.
- The data are a single snapshot: they show who left, not when or why.

## Tools

Python, pandas, NumPy, scikit-learn, imbalanced-learn, statsmodels, matplotlib, seaborn, Google Colab.

## Main references

- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321-357.
- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32.
- Verbeke, W., Dejaeger, K., Martens, D., Hur, J., & Baesens, B. (2012). New insights into churn prediction in the telecommunication sector: A profit driven data mining approach. *European Journal of Operational Research, 218*(1), 211-229.
- Verbraken, T., Verbeke, W., & Baesens, B. (2013). A novel profit maximizing metric for measuring classification performance of customer churn prediction models. *IEEE Transactions on Knowledge and Data Engineering, 25*(5), 961-973.
- Lemmens, A., & Gupta, S. (2020). Managing churn to maximize profits. *Marketing Science, 39*(5), 956-973.

The full reference list is in the paper (`reports/`).

## Author

Fritz Arnold Meno Njikam, Department of Mathematics and Statistics, Austin Peay State University.
Supervisor: Dr. Bhuiyan.

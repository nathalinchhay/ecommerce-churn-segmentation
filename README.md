# E-Commerce Customer Churn Prediction & Segmentation

**Which online shoppers are likely to stop buying, and which customer groups should a retention team focus on?**

This repo is part of my DATA 485 capstone at Bellevue College (Fall 2026). It covers customer segmentation with K-Means and churn prediction with Logistic Regression, Random Forest and XGBoost, using 8,000 customers and 25,000 orders.

**Tools:** Python · pandas · scikit-learn · statsmodels · XGBoost · imbalanced-learn · SQL (SQLite) · matplotlib / seaborn · Google Colab

---

## Key findings

| | Finding |
|---|---|
| 🎯 **Churn is rare** | 715 of 8,000 customers churned (**8.9%**). A model that predicts "no churn" for everyone is 91% accurate and useless, so I evaluated models on ROC-AUC, PR-AUC, precision and recall rather than accuracy. |
| 🛒 **New, low-spend customers churn most** | Customers with only **1 order churn at 29.8%**, compared with about 6% for customers with 6 or more orders. Customers who spent **under $100 churn at 24.0%**, compared with 6–9% for everyone else. |
| 👥 **One segment is the clear retention target** | K-Means found a low-spend group (2,384 customers, about $234 spent and 5 orders on average) that churns at **14.0%**. That is roughly **double** the other three segments (6.1–8.1%). |
| 🔁 **Purchase frequency is the dimension that matters** | Of the four project dimensions, only purchase frequency strongly separates churners. **Low-frequency customers (1–5 orders) churn at 16.4%**, vs 6.1–6.8% for every other group (p < 0.001). |
| 💳 **Tier, channel and order value barely matter** | Platinum members spend almost 2× more than Free members ($2,601 vs $1,393), but churn rates across tiers are similar (7.1–9.9%, p = 0.011). Acquisition channel (8.1–9.9%, p = 0.68) and average order value (8.6–9.4%, p = 0.80) show no significant difference. |
| 📈 **Best model: a simple Logistic Regression** | After backward elimination it uses 4 features. Its **test ROC-AUC is 0.669** and its **PR-AUC is 0.193, about 2.2× better than random (0.089)**. It beat tuned Random Forest (0.624) and XGBoost (0.650). |

## Business recommendation

1. **Focus retention on the first few orders.** A "second-order" incentive (a discount or free shipping after the first purchase) targets the customers whose churn rate is up to 5× higher.
2. **Use the model as a ranking tool, not a yes/no answer.** At the tuned threshold, it flags 173 of 1,600 test customers and catches 44 real churners. That is 25% precision vs the 9% base rate, so outreach is about 2.8× more efficient than contacting customers at random.
3. **Target by purchase frequency, not by tier, channel or order value.** Low-frequency customers churn at 15–17% at *every* order-value level, while tier, channel and order value barely move the churn rate.

---

## Data

- **Source:** Kaggle, *E-Commerce Customer Behavior & Sales 2020-2026*. The data is **synthetic**, which turned out to matter (see Limitations).
- `customers.csv`: 8,000 customers, 20 columns, with a pre-labeled binary `churned` target
- `orders.csv`: 25,000 orders, Jan 2020 to Mar 2026

The CSVs are not included in this repo. Download them from Kaggle. The notebook builds the cleaned modeling table itself.

## Approach

**Preparation**
- Applied a log1p transform to the skewed money and count fields (total spend skewness went from **6.15 to -0.28**). Standard scaling is done inside each model pipeline so the test set never leaks into it.
- One-hot encoded acquisition channel and ordinal encoded membership tier.
- Dropped `days_since_last_purchase` (**target leakage**: customers inactive for more than 183 days churn at 44% vs 7%, so it largely restates the label). Left `reviews_given` (r = 0.82 with total orders) and `age` (no signal) out of the core factors, but tested them later in feature selection.

**Churn by dimension**
- Compared churn across the project's four dimensions, using a chi-square test and a one-factor logistic regression for each.

| Dimension | Churn range across groups | Gap | p-value |
|---|---|---|---|
| Purchase frequency (order-count quartiles) | 6.1% – 16.4% | **10.3 pts** | < 0.001 |
| Membership tier | 7.1% – 9.9% | 2.8 pts | 0.011 |
| Acquisition channel | 8.1% – 9.9% | 1.8 pts | 0.68 |
| Customer value tier (AOV quartiles) | 8.6% – 9.4% | 0.8 pts | 0.80 |

<img src="images/churn_frequency_x_value.png" width="60%" />

**Segmentation**
- K-Means on six standardized behavioral features, with K chosen using the elbow and silhouette methods (K = 4, silhouette 0.185).

**Churn modeling**
- 80/20 stratified split. 5-fold stratified CV on the training data only, with the test set used once.
- Class imbalance handled with `class_weight="balanced"` / `scale_pos_weight`. SMOTE was also tested and gave no gain.
- **Multicollinearity:** VIFs of 118 (spend), 86 (orders) and 39 (AOV), so I compared backward elimination with VIF screening.
- **Outliers:** checked with standardized deviance residuals and Cook's distance. No rows exceeded |3|, and the high-influence rows were almost all churners (99.8%), so removing them would have deleted the minority class. All rows were kept.
- **Threshold tuning:** picked on training CV by maximizing F1 (0.61), then applied to the test set.

![Model comparison](images/model_comparison.png)

### Final model (Logistic Regression, 4 features)

| Feature | Coefficient | Direction |
|---|---|---|
| total_orders (log) | +2.31 | ↑ churn |
| total_spend_usd (log) | −2.42 | ↓ churn |
| avg_order_value_usd (log) | +2.45 | ↑ churn |
| Acquired via Organic Search | −0.21 | ↓ churn |

Orders, spend and AOV are tied together (spend ≈ orders × AOV), so their coefficients should be read as a group. **Customers who spend more overall churn less**, and organic-search customers are slightly more loyal.

| Threshold | Precision | Recall | F1 | Customers flagged |
|---|---|---|---|---|
| Default 0.50 | 14.9% | 52.4% | 0.232 | 503 |
| Tuned 0.61 | 25.4% | 30.8% | 0.278 | 173 |

<p float="left">
  <img src="images/precision_recall_curve.png" width="45%" />
  <img src="images/feature_importance.png" width="50%" />
</p>

---

## Limitations

- **Modest predictive power.** A ROC-AUC of about 0.67 means the features carry only part of the churn signal.
- **The churn label isn't documented.** Kaggle doesn't say how `churned` was created, and it looks tied to inactivity.
- **The two files don't agree.** For the same customer, the customer file and order file are essentially uncorrelated (r ≈ −0.02 for order counts and for spend). This is consistent with synthetic data.
- **Future churn couldn't be predicted.** Using order history up to a cutoff date to predict "no order in the next 12 months" scored an AUC of **0.49–0.50**, no better than chance. I'm reporting this result rather than hiding it.
- **Weak cluster structure.** A silhouette of 0.185 means the segments overlap. They are useful for describing customers, not clean groups.

**Next steps:** test on real transaction data with a clearly defined churn window, and add behavioral signals such as site visits, support tickets and email engagement.

---

## Repo structure

```
ecommerce_churn_segmentation.ipynb   ⭐ the full project in one notebook
images/                              charts used in this README
requirements.txt
```

The notebook runs from top to bottom in 11 sections:

1. Setup and data loading
2. **Data preparation**: quality checks, leakage check, log transforms, encoding, frequency and value segments
3. Exploratory analysis
4. **SQL**: churn by order and spend bands (SQLite)
5. **Churn by dimension**: membership tier, acquisition channel, purchase frequency, value tier
6. Customer segmentation (K-Means)
7. Baseline churn models
8. Improving the model: outliers, feature selection, threshold tuning, tuned RF/XGBoost, SMOTE
9. Adding order-history features
10. Can we predict *future* churn?
11. Conclusions

**Run it:** open the notebook in Google Colab, choose **Runtime → Run all**, and upload `customers.csv` and `orders.csv` from Kaggle when prompted. To run locally, use `pip install -r requirements.txt` and put both CSVs next to the notebook.

## My role

This project started as a three-person team capstone. **My role:** Business Data Analyst and lead for the Membership Tier dimension. I chose the dataset, served as the team's contact with the professor, wrote the segmentation methodology, and built the modeling, feature selection and validation work.

<sub>All code in this repo is my own. For the parts my teammates led in the original project, I wrote my own versions so the project runs end to end from the raw data.</sub>

---

📫 [GitHub](https://github.com/nathalinchhay)

# Customer Cross-Sell Propensity Modeling

Ranks existing health-insurance customers by their likelihood of buying vehicle insurance,
so a sales team with a fixed capacity of **20,000 calls** reaches as many interested customers as possible.

**Serving API:** [customer-propensity-api](https://github.com/abhinavsinghrana297-lab/customer-propensity-api)

## Business problem

The insurer wants to cross-sell vehicle insurance to its existing customers, but can only call 20,000 of them.
This is a **ranking problem under fixed capacity**, not plain classification: the business fixes *how many* to call,
the model decides *who*. Only ~12% of customers are interested, so accuracy is meaningless.
The metrics are **recall@k** (share of all interested customers reached in the top k), precision@k, lift, and cumulative gains.

## Results (held-out set, evaluated once)

| Strategy (top 15.7% contacted ≈ 20,000 of 127,037) | Recall@k | Precision@k | Lift |
|---|---|---|---|
| Random calling | 15.7% | 12.3% | 1.0x |
| Business rule ("not insured + vehicle damaged") | 32.3% | 25.1% | 2.05x |
| **LightGBM (tuned)** | **47.8%** | **37.2%** | **3.03x** |

- ROC-AUC 0.859. About 80% of interested customers are reached by contacting the top 30%.
- On the 127K scoring population, 20,000 calls are expected to reach ~7,400 interested customers
  (vs ~2,450 random, ~5,030 with the business rule).
- Note: the target is *interest*, not purchase.

## Approach

- **Data:** Kaggle "Health Insurance Cross Sell Prediction": 381,109 labeled customers, 127,037 unlabeled to score.
- **Split first:** 80/20 stratified hold-out, untouched until the final evaluation; EDA on the training part only.
- **EDA:** 98% of interested customers sit in one segment ("not insured + vehicle damaged", ~48% of customers);
  the real modeling task is ranking *within* it. Age is hump-shaped (peak 30–49), sales channel is strong,
  Channel × Age interact, and `Vintage` is uniform noise (dropped).
- **Features:** binary/ordinal encodings; rare and unseen Region/Channel codes mapped to "Other" (<0.1% of rows);
  fixed-order categories (`pl.Enum`) so training and serving encode identically.
- **Validation:** 5-fold stratified CV with fold ids saved; paired fold-by-fold comparisons;
  early stopping on an inner split so validation folds never influence training.
- **Benchmark (CV recall@k):** LightGBM 47.6%, XGBoost 47.5%, Random Forest 47.2%, Extra Trees 47.2%,
  KNN (k=50) 45.7%, Logistic Regression 44.8%, rule baseline 32.2%.
- **Tuning:** Optuna (50 trials) on mean recall@k, adopted only after a pre-registered paired test (+0.35 pt, 3.8 SE).
- **Explainability:** SHAP. Global and within-segment importance, individual waterfalls,
  and confirmation that the model learned the Channel × Age interaction found in EDA.

## Reproduce

```bash
pip install -r requirements-dev.txt
python -m src.train
```

Training is deterministic: the same data and code produce a byte-identical model file.
Outputs (`models/`): the LightGBM model, `feature_config.json`, golden test customers and a model card.
They are published as **GitHub Release v1.0.0**, which the API repo consumes.

## Repository structure

```
notebooks/   split, EDA, feature engineering, validation / benchmark / tuning / SHAP
src/         features.py, metrics.py, train.py
```

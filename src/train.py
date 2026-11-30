import json
from pathlib import Path

import lightgbm as lgb
import polars as pl
from sklearn.metrics import roc_auc_score

import numpy as np
from datetime import date


from src.features import MIN_SHARE, fit_keep_lists, encode_simple, encode_categories
from src.metrics import CONTACT_RATE, recall_precision_at_k

RAW_FIELDS = ["Gender", "Age", "Driving_License", "Region_Code", "Previously_Insured",
              "Vehicle_Age", "Vehicle_Damage", "Annual_Premium", "Policy_Sales_Channel"]

DATA = Path("data_processed")
OUT = Path("models")
MODEL_VERSION = "1.0.0"
CAT_COLS = ["Region_Code", "Policy_Sales_Channel"]
FEATURES = ["Gender", "Age", "Driving_License", "Region_Code", "Previously_Insured",
            "Vehicle_Age", "Vehicle_Damage", "Annual_Premium", "Policy_Sales_Channel"]
N_TREES = 392
PARAMS = {
    "learning_rate": 0.03277499945407098,
    "num_leaves": 29,
    "min_child_samples": 159,
    "colsample_bytree": 0.5849960742245214,
    "subsample": 0.9025564753581482,
    "subsample_freq": 1,
    "reg_lambda": 0.0030488310429051396,
    "cat_smooth": 41.49814880961419,
    "random_state": 42,
    "deterministic": True,
    "force_col_wise": True,
    "verbose": -1,
}


def to_xy(df, keep):
    enc = encode_categories(encode_simple(df), keep)
    return enc.select(FEATURES).to_pandas(), enc["Response"].to_numpy()

def top_reasons(booster, X, n=3):
    contrib = booster.predict(X, pred_contrib=True)[:, :-1]   # last column is the base value
    out = []
    for row in contrib:
        idx = np.argsort(-np.abs(row))[:n]
        out.append([{"feature": FEATURES[j], "contribution": round(float(row[j]), 4)} for j in idx])
    return out


def make_golden(hold, X_hold, scores, booster, keep):
    cutoff = np.quantile(scores, 1 - CONTACT_RATE)
    order = np.argsort(scores)
    chan = hold["Policy_Sales_Channel"].cast(pl.Int64).to_numpy()
    other_rows = np.where(~np.isin(chan, keep["Policy_Sales_Channel"]))[0]
    picks = {
        "highest_score": int(order[-1]),
        "borderline": int(np.argmin(np.abs(scores - cutoff))),
        "median": int(order[len(order) // 2]),
        "lowest_score": int(order[0]),
        "rare_channel_other": int(other_rows[0]),
    }
    reasons = top_reasons(booster, X_hold.iloc[list(picks.values())])
    golden = []
    for (case, i), r in zip(picks.items(), reasons):
        raw = hold.row(i, named=True)
        inp = {f: raw[f] for f in RAW_FIELDS}
        inp["Region_Code"] = int(inp["Region_Code"])
        inp["Policy_Sales_Channel"] = int(inp["Policy_Sales_Channel"])
        golden.append({"case": case, "id": raw["id"], "input": inp,
                       "expected_score": float(scores[i]), "expected_reasons": r})
    return golden

def main():
    train = pl.read_parquet(DATA / "train_part.parquet")
    hold = pl.read_parquet(DATA / "holdout.parquet")

    keep = fit_keep_lists(train, CAT_COLS)
    X_train, y_train = to_xy(train, keep)
    X_hold, y_hold = to_xy(hold, keep)

    model = lgb.LGBMClassifier(n_estimators=N_TREES, **PARAMS)
    model.fit(X_train, y_train)

    scores = model.predict_proba(X_hold)[:, 1]
    recall, precision = recall_precision_at_k(y_hold, scores)
    metrics = {
        "holdout_recall_at_k": round(float(recall), 4),
        "holdout_precision_at_k": round(float(precision), 4),
        "holdout_lift_at_k": round(float(recall / CONTACT_RATE), 2),
        "holdout_auc": round(float(roc_auc_score(y_hold, scores)), 4),
    }
    print(metrics)

    OUT.mkdir(exist_ok=True)
    model.booster_.save_model(str(OUT / "lgbm_model.txt"))
    config = {
        "model_version": MODEL_VERSION,
        "features": FEATURES,
        "cat_cols": CAT_COLS,
        "min_share": MIN_SHARE,
        "keep": keep,
        "contact_rate": CONTACT_RATE,
        "n_estimators": N_TREES,
        "params": PARAMS,
        "metrics": metrics,
    }
    (OUT / "feature_config.json").write_text(json.dumps(config, indent=2))
    print("saved model and feature_config to", OUT)


    golden = make_golden(hold, X_hold, scores, model.booster_, keep)
    (OUT / "golden_customers.json").write_text(json.dumps(golden, indent=2))

    card = {
        "model_version": MODEL_VERSION,
        "trained_on": str(date.today()),
        "model": f"LightGBM binary classifier, {N_TREES} trees, deterministic",
        "target": "Response = 1 if the customer said they are interested in vehicle insurance (interest, not purchase)",
        "training_data": f"{len(y_train)} labeled customers (80% stratified split of Kaggle train.csv); hold-out not used for training",
        "intended_use": "Rank existing health-insurance customers for a vehicle-insurance call campaign with fixed capacity (20,000 calls)",
        "metrics_holdout": metrics,
        "baseline_holdout": "Rule 'not insured + vehicle damaged': recall@k 0.3228, lift 2.05",
        "limitations": [
            "Predicts interest, not purchase; revenue needs an assumed conversion rate",
            "Gender kept by a pre-registered test (+0.12 pt recall); could be removed after a fairness review at almost no cost",
            "Region/Channel codes that were rare or unseen in training are mapped to 'Other'",
        ],
    }
    (OUT / "model_card.json").write_text(json.dumps(card, indent=2))

if __name__ == "__main__":
    
    main()
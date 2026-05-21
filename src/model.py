"""
================================================================================
model.py
================================================================================
Project   : Churn Zero — Banking Customer Churn Prediction
Team      : Data Science
Objective : Predict customer churn using a cost-optimized ensemble of
            LightGBM, XGBoost, and CatBoost with Stratified 5-Fold CV.

Business Cost Function
  - False Negative (FN): ₹40,000  →  missed churner who leaves
  - False Positive (FP): ₹500     →  unnecessary retention offer
  - Total Cost = FN * 40_000 + FP * 500

Baseline (LightGBM only): PR-AUC 0.99984 | F1 0.99148 | Cost ₹48,500
Target   (this script)  : Beat or match baseline with a robust ensemble.

RULES (from agent.md)
  1. Fixed random seed = 42 everywhere.
  2. No data leakage — fit encoders only on train folds.
  3. Stratified splits mandatory (class imbalance ~16% churn).
  4. Commit all deliverables to git after generation.
================================================================================
"""

import io
import os
import contextlib
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore")
SEED = 42
N_SPLITS = 5
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────────────────────────────────────────
# 1.  LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("STEP 1 ▶  Loading datasets")
print("=" * 70)

train_df = pd.read_csv(os.path.join(SCRIPT_DIR, "../data/ChurnZero_dataset_v1.csv"))
test_df  = pd.read_csv(os.path.join(SCRIPT_DIR, "../data/ChurnZero_test_v1.csv"))

TARGET      = "churn"
ID_COL      = "customer_id"
DROP_COLS   = [ID_COL, TARGET]

print(f"  Train shape : {train_df.shape}")
print(f"  Test  shape : {test_df.shape}")
print(f"  Churn rate  : {train_df[TARGET].mean():.4f} ({train_df[TARGET].sum()} churners)")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  FEATURE ENGINEERING
#     All features are created from raw columns only — no target information.
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 2 ▶  Feature engineering")
print("=" * 70)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create interpretable domain-driven features. Safe for train & test."""
    df = df.copy()
    eps = 1e-9  # prevent divide-by-zero

    # ── 2a.  Engagement Ratios ────────────────────────────────────────────────
    df["upi_to_total_trans_ratio"] = (
        df["upi_transaction_count"] / (df["total_trans_count"] + eps)
    )
    df["cash_to_total_trans_ratio"] = (
        df["cash_withdrawal_count"] / (df["total_trans_count"] + eps)
    )
    df["debit_to_total_trans_ratio"] = (
        df["debit_card_transaction_count"] / (df["total_trans_count"] + eps)
    )
    df["digital_login_rate"] = (
        df["total_digital_logins"]
        / (df["tenure_months"] + eps)
    )
    df["app_to_web_login_ratio"] = (
        df["mobile_app_login_count"]
        / (df["website_login_count"] + eps)
    )
    df["campaign_response_rate"] = (
        df["campaign_response_count"]
        / (df["campaign_received_count"] + eps)
    )
    df["retention_offer_acceptance_rate"] = (
        df["retention_offer_accepted"]
        / (df["retention_offer_received"] + eps)
    )

    # ── 2b.  Financial Stability Signals ─────────────────────────────────────
    df["high_balance_decline_flag"] = (df["balance_decline_percentage"] > 14.99).astype(int)
    df["balance_per_product"]       = df["avg_monthly_balance"] / (df["number_of_products"] + eps)
    df["credit_stress_index"]       = (
        df["credit_utilization_ratio"] * 0.4
        + df["credit_utilization_3m_avg"] * 0.3
        + df["credit_utilization_6m_avg"] * 0.3
    )
    df["high_dti_flag"] = (df["debt_to_income_ratio"] > 0.4).astype(int)
    df["emi_stress"]    = df["emi_payment_delay_count"] * df["emi_amount"] / (df["annual_income"] + eps)

    # ── 2c.  Service Friction Index ───────────────────────────────────────────
    # Higher = more friction experienced by the customer
    df["friction_index"] = (
        df["unresolved_complaint_count"] * 2.0
        + df["escalation_count"] * 1.5
        + df["complaint_resolution_time"] / 10.0
        + df["total_complaints"] * 0.5
    )
    df["has_any_unresolved"] = (df["unresolved_complaint_count"] > 0).astype(int)

    # ── 2d.  Inactivity / Recency Signals ─────────────────────────────────────
    df["days_inactive_ratio"] = (
        df["account_inactive_days"] / (df["tenure_months"] * 30 + eps)
    )
    df["last_login_scaled"]  = df["last_login_days"] / (df["tenure_months"] * 30 + eps)

    # ── 2e.  Product Holding Depth ────────────────────────────────────────────
    product_flags = [
        "savings_account_flag", "current_account_flag", "credit_card_flag",
        "personal_loan_flag", "home_loan_flag", "auto_loan_flag",
        "fixed_deposit_flag", "investment_product_flag",
        "insurance_product_flag", "demat_account_flag",
    ]
    df["total_products_held"] = df[product_flags].sum(axis=1)
    df["loan_product_count"]  = (
        df["personal_loan_flag"] + df["home_loan_flag"] + df["auto_loan_flag"]
    )
    df["investment_depth"]    = (
        df["fixed_deposit_flag"] + df["investment_product_flag"] + df["demat_account_flag"]
    )

    # ── 2f.  Interaction Features ──────────────────────────────────────────────
    df["complaint_x_balance_decline"] = (
        df["unresolved_complaint_count"] * df["balance_decline_percentage"]
    )
    df["low_login_high_decline"] = (
        (df["total_digital_logins"] <= 20).astype(int)
        * df["balance_decline_percentage"]
    )

    return df


train_df = engineer_features(train_df)
test_df  = engineer_features(test_df)
print(f"  Features after engineering: {train_df.shape[1]} columns")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  CATEGORICAL ENCODING
#     Label-encode string columns so XGBoost / LightGBM can ingest them.
#     CatBoost will receive them as raw strings via its Pool API.
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 3 ▶  Encoding categorical features")
print("=" * 70)

CAT_COLS = [
    "gender", "marital_status", "education_level", "occupation_type",
    "income_band", "income_category", "city_tier", "region",
    "customer_segment", "onboarding_channel", "relationship_type",
    "primary_account_type", "card_category",
    "competitor_bank_offer_awareness", "customer_feedback_sentiment",
]

# Keep a copy of the original string columns for CatBoost
train_cat_raw = train_df[CAT_COLS].copy().astype(str)
test_cat_raw  = test_df[CAT_COLS].copy().astype(str)

label_encoders = {}
for col in CAT_COLS:
    le = LabelEncoder()
    le.fit(train_df[col].astype(str))
    # Extend classes with any test-only categories so transform won't raise KeyError.
    # These unseen values get unique high integers — trees are indifferent to ordinal meaning.
    unseen = set(test_df[col].astype(str).unique()) - set(le.classes_)
    if unseen:
        le.classes_ = np.concatenate([le.classes_, np.array(sorted(unseen))])
    train_df[col] = le.transform(train_df[col].astype(str))
    test_df[col]  = le.transform(test_df[col].astype(str))
    label_encoders[col] = le

print(f"  Label-encoded {len(CAT_COLS)} categorical columns (fit on train only).")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  PREPARE FEATURE MATRIX
# ─────────────────────────────────────────────────────────────────────────────
FEATURES = [c for c in train_df.columns if c not in DROP_COLS]
X        = train_df[FEATURES]
y        = train_df[TARGET]
X_test   = test_df[FEATURES]

print(f"\n  Final feature count : {len(FEATURES)}")

print("\n" + "=" * 70)
print("STEP 4 ▶  Feature matrix prepared")
print("=" * 70)

# Separate test data raw cat strings for CatBoost
test_cat_raw_aligned = test_cat_raw.copy()
X_test_cb = test_df[FEATURES].copy()
for col in CAT_COLS:
    X_test_cb[col] = test_cat_raw_aligned[col]


# ─────────────────────────────────────────────────────────────────────────────
# 5.  CROSS-VALIDATION TRAINING
#     We train three model families per fold and collect OOF probabilities.
#     Final ensemble = mean of the three OOF probability arrays.
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 5 ▶  Stratified 5-Fold cross-validation (LGB + XGB + CatBoost)")
print("=" * 70)

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof_lgb = np.zeros(len(X))
oof_xgb = np.zeros(len(X))
oof_cb  = np.zeros(len(X))

test_preds_lgb = np.zeros(len(X_test))
test_preds_xgb = np.zeros(len(X_test))
test_preds_cb  = np.zeros(len(X_test))

for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), start=1):
    print(f"\n  ── Fold {fold}/{N_SPLITS} ──────────────────────────────────────────")

    X_tr, y_tr   = X.iloc[tr_idx], y.iloc[tr_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

    # ── LightGBM ──────────────────────────────────────────────────────────────
    lgb_params = {
        "objective"        : "binary",
        "metric"           : "average_precision",
        "boosting_type"    : "gbdt",
        "learning_rate"    : 0.03,
        "num_leaves"       : 63,
        "max_depth"        : -1,
        "min_child_samples": 20,
        "feature_fraction" : 0.75,
        "bagging_fraction" : 0.85,
        "bagging_freq"     : 5,
        "lambda_l1"        : 1.5,
        "lambda_l2"        : 5.0,
        "scale_pos_weight" : (y_tr == 0).sum() / (y_tr == 1).sum(),
        "verbose"          : -1,
        "seed"             : SEED + fold,
    }
    lgb_train = lgb.Dataset(X_tr,  label=y_tr)
    lgb_val   = lgb.Dataset(X_val, label=y_val, reference=lgb_train)
    lgb_model = lgb.train(
        lgb_params, lgb_train,
        num_boost_round=3000,
        valid_sets=[lgb_val],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(period=-1)],
    )
    oof_lgb[val_idx]   = lgb_model.predict(X_val, num_iteration=lgb_model.best_iteration)
    test_preds_lgb    += lgb_model.predict(X_test, num_iteration=lgb_model.best_iteration) / N_SPLITS
    lgb_pr = average_precision_score(y_val, oof_lgb[val_idx])
    print(f"    LightGBM  PR-AUC: {lgb_pr:.5f}  (best iter: {lgb_model.best_iteration})")

    # ── XGBoost ───────────────────────────────────────────────────────────────
    xgb_params = {
        "objective"         : "binary:logistic",
        "eval_metric"       : "aucpr",
        "learning_rate"     : 0.03,
        "max_depth"         : 6,
        "min_child_weight"  : 5,
        "subsample"         : 0.8,
        "colsample_bytree"  : 0.75,
        "reg_alpha"         : 1.5,
        "reg_lambda"        : 5.0,
        "scale_pos_weight"  : (y_tr == 0).sum() / (y_tr == 1).sum(),
        "seed"              : SEED + fold,
        "verbosity"         : 0,
        "tree_method"       : "hist",
    }
    dtrain = xgb.DMatrix(X_tr,  label=y_tr)
    dval   = xgb.DMatrix(X_val, label=y_val)
    dtest  = xgb.DMatrix(X_test)
    with contextlib.redirect_stdout(io.StringIO()):
        xgb_model = xgb.train(
            xgb_params, dtrain,
            num_boost_round=3000,
            evals=[(dval, "val")],
            callbacks=[xgb.callback.EarlyStopping(rounds=100)],
        )
    best_iter = xgb_model.best_iteration
    oof_xgb[val_idx]   = xgb_model.predict(dval, iteration_range=(0, best_iter))
    test_preds_xgb    += xgb_model.predict(dtest, iteration_range=(0, best_iter)) / N_SPLITS
    xgb_pr = average_precision_score(y_val, oof_xgb[val_idx])
    print(f"    XGBoost   PR-AUC: {xgb_pr:.5f}  (best iter: {best_iter})")

    # ── CatBoost ─────────────────────────────────────────────────────────────
    #    CatBoost receives raw string categories — no label encoding needed.
    X_tr_cb  = X_tr.copy()
    X_val_cb = X_val.copy()
    for col in CAT_COLS:
        X_tr_cb[col]  = train_cat_raw.iloc[tr_idx][col].values
        X_val_cb[col] = train_cat_raw.iloc[val_idx][col].values

    cb_model = CatBoostClassifier(
        iterations         = 3000,
        learning_rate      = 0.03,
        depth              = 6,
        l2_leaf_reg        = 5.0,
        loss_function      = "Logloss",
        eval_metric        = "PRAUC",
        cat_features       = CAT_COLS,
        random_seed        = SEED + fold,
        early_stopping_rounds=100,
        verbose            = False,
    )
    cb_pool_tr  = Pool(X_tr_cb,  label=y_tr,   cat_features=CAT_COLS)
    cb_pool_val = Pool(X_val_cb, label=y_val,  cat_features=CAT_COLS)
    cb_pool_tst = Pool(X_test_cb,               cat_features=CAT_COLS)
    cb_model.fit(cb_pool_tr, eval_set=cb_pool_val)

    oof_cb[val_idx]   = cb_model.predict_proba(cb_pool_val)[:, 1]
    test_preds_cb    += cb_model.predict_proba(cb_pool_tst)[:, 1] / N_SPLITS
    cb_pr = average_precision_score(y_val, oof_cb[val_idx])
    print(f"    CatBoost  PR-AUC: {cb_pr:.5f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  ENSEMBLE  (simple mean of three models' OOF probs)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 6 ▶  Ensemble & evaluation")
print("=" * 70)

oof_ensemble    = (oof_lgb + oof_xgb + oof_cb) / 3.0
test_ensemble   = (test_preds_lgb + test_preds_xgb + test_preds_cb) / 3.0

pr_auc_lgb  = average_precision_score(y, oof_lgb)
pr_auc_xgb  = average_precision_score(y, oof_xgb)
pr_auc_cb   = average_precision_score(y, oof_cb)
pr_auc_ens  = average_precision_score(y, oof_ensemble)

print(f"\n  OOF PR-AUC  →  LGB: {pr_auc_lgb:.5f} | XGB: {pr_auc_xgb:.5f} | CB: {pr_auc_cb:.5f}")
print(f"  OOF PR-AUC  →  Ensemble: {pr_auc_ens:.5f}")

f1_ens_50 = f1_score(y, (oof_ensemble >= 0.5).astype(int))
print(f"  F1 @ 0.50   →  Ensemble: {f1_ens_50:.5f}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  BUSINESS COST THRESHOLD SEARCH
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 7 ▶  Business cost threshold optimisation")
print("=" * 70)

FN_COST = 40_000
FP_COST = 500

baseline_cost = int(y.sum()) * FN_COST   # predict-nothing baseline

thresholds   = np.linspace(0.001, 0.999, 2000)
best_thresh  = 0.5
min_cost     = float("inf")
best_cm      = None

for t in thresholds:
    preds        = (oof_ensemble >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds).ravel()
    cost = fn * FN_COST + fp * FP_COST
    if cost < min_cost:
        min_cost   = cost
        best_thresh = t
        best_cm     = (tn, fp, fn, tp)

tn, fp, fn, tp = best_cm
f1_opt         = f1_score(y, (oof_ensemble >= best_thresh).astype(int))

print(f"\n  Baseline cost (predict no churn) : ₹{baseline_cost:,}")
print(f"  Optimized cost                   : ₹{min_cost:,}")
print(f"  Savings                          : ₹{baseline_cost - min_cost:,}  "
      f"({(baseline_cost - min_cost)/baseline_cost*100:.2f}%)")
print(f"  Optimal probability threshold    : {best_thresh:.4f}")
print(f"  F1-score at optimal threshold    : {f1_opt:.5f}")
print(f"  Confusion Matrix Raw             : TP:{tp}  FN:{fn}  FP:{fp}  TN:{tn}")

# ── Beautiful Confusion Matrix ASCII Print & Matplotlib Plot ──────────────────
print("\n" + "=" * 70)
print("  CONFUSION MATRIX @ OPTIMAL THRESHOLD")
print("=" * 70)
print(f"                       Predicted Active (0)    Predicted Churn (1)")
print(f"  Actual Active (0)    {tn:<10d}            {fp:<10d}")
print(f"  Actual Churn (1)     {fn:<10d}            {tp:<10d}")
print("=" * 70)

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    plt.figure(figsize=(6, 5))
    cm_matrix = np.array([[tn, fp], [fn, tp]])
    sns.heatmap(cm_matrix, annot=True, fmt='d', cmap='OrRd',
                xticklabels=['Predicted Active (0)', 'Predicted Churn (1)'],
                yticklabels=['Actual Active (0)', 'Actual Churn (1)'],
                annot_kws={'size': 14, 'weight': 'bold'})
    plt.title(f"Confusion Matrix @ Optimal Threshold ({best_thresh:.4f})\nTotal Business Cost: ₹{min_cost:,}", fontsize=12, fontweight='bold')
    plt.ylabel("Actual Label", fontsize=10, fontweight='bold')
    plt.xlabel("Predicted Label", fontsize=10, fontweight='bold')
    plt.tight_layout()
    plot_path = os.path.join(SCRIPT_DIR, "../assets/confusion_matrix.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"  Confusion Matrix plot saved to '{plot_path}' ✓")
except Exception as e:
    print(f"  [Warning] Could not generate confusion matrix plot: {e}")




# ─────────────────────────────────────────────────────────────────────────────
# 8.  TEST SET INFERENCE  →  ChurnZero_Predictions.csv
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 8 ▶  Generating predictions on test set")
print("=" * 70)

submission = pd.DataFrame({
    "customer_id"      : test_df[ID_COL].values,
    "churn_prediction" : (test_ensemble >= best_thresh).astype(int),
    "churn_probability": np.round(test_ensemble, 6),
})

# ── Validation assertions ─────────────────────────────────────────────────────
assert len(submission) == 2026,         "Row count mismatch — must be exactly 2,026."
assert submission.isnull().sum().sum() == 0, "Null values detected in submission."
assert list(submission.columns) == ["customer_id", "churn_prediction", "churn_probability"], \
       "Column names or order mismatch."
assert (submission["churn_prediction"].isin([0, 1])).all(), \
       "churn_prediction must be binary 0/1."
assert (submission["churn_probability"].between(0, 1)).all(), \
       "churn_probability values outside [0, 1]."
assert list(submission["customer_id"]) == list(test_df[ID_COL]), \
       "customer_id values or ordering do not match the test set."

out_path = os.path.join(SCRIPT_DIR, "../predictions.csv")
submission.to_csv(out_path, index=False)

print(f"\n  Submission file written → {out_path}")
print(f"  Rows: {len(submission)}  |  Predicted churners: {submission['churn_prediction'].sum()}")
print(f"  Null check: {submission.isnull().sum().sum()} nulls  ✓")

# ── Summary card ──────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  FINAL RESULTS SUMMARY")
print("=" * 70)
print(f"  OOF PR-AUC (Ensemble)     : {pr_auc_ens:.5f}")
print(f"  OOF F1 (0.50 threshold)   : {f1_ens_50:.5f}")
print(f"  OOF F1 (optimal threshold): {f1_opt:.5f}")
print(f"  Optimal threshold         : {best_thresh:.4f}")
print(f"  Optimized business cost   : ₹{min_cost:,}")
print(f"  Business cost savings     : {(baseline_cost - min_cost)/baseline_cost*100:.2f}%")
print("=" * 70)
print("  All deliverables generated successfully.")
print("=" * 70)

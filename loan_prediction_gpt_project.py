# Winning pipeline for "Predicting Loan Payback - Playground Series"
# Rewritten from user's notebook at: /mnt/data/loan-prediction-prediction-gpu-complete-test.ipynb
# This is a single-file, reproducible pipeline that:
# - loads data (place your train/test CSV paths below)
# - builds robust preprocessing & feature engineering
# - trains a model zoo with OOF predictions (XGB, LGBM, CatBoost, RF)
# - creates stacked/meta model and optimized blend
# - saves submission.csv
#
# USAGE: edit paths in `PATHS` dict, run on GPU/CPU as available.

import os
import gc
import json
import time
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Optional libs (install if missing): category_encoders, lightgbm, xgboost, catboost
import category_encoders as ce
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize

# ---------------------
# CONFIG / PATHS
# ---------------------
PATHS = {
    "train_csv": "data/train.csv",   # replace if different
    "test_csv":  "data/test.csv",    # replace if different
    "loan_dataset_csv": "/data/loan_dataset_20000.csv",  # external 20k
    "notebook_source": "/mnt/data/loan-prediction-prediction-gpu-complete-test.ipynb",
    "submission_csv": "submission.csv"
}

SEED = 42
NFOLD = 5
TARGET = "loan_paid_back"
IDCOL = "id"

# ---------------------
# UTILITIES
# ---------------------

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)

set_seed(SEED)


def reduce_mem(df: pd.DataFrame) -> pd.DataFrame:
    # safe memory reductions for numeric columns
    start_mem = df.memory_usage().sum() / 1024**2
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object:
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min >= np.iinfo(np.int8).min and c_max <= np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min >= np.iinfo(np.int16).min and c_max <= np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                else:
                    df[col] = df[col].astype(np.int64)
            else:
                df[col] = pd.to_numeric(df[col], downcast='float')
    end_mem = df.memory_usage().sum() / 1024**2
    #print(f"Mem. usage decreased from {start_mem:.2f} MB to {end_mem:.2f} MB")
    return df


# ---------------------
# LOAD DATA
# ---------------------

def load_data(paths=PATHS):
    train = pd.read_csv(paths['train_csv'])
    test = pd.read_csv(paths['test_csv'])
    # optional external dataset for augmentation/feature engineering
    if os.path.exists(paths['loan_dataset_csv']):
        loan_ds = pd.read_csv(paths['loan_dataset_csv'])
    else:
        loan_ds = None
    return train, test, loan_ds


# ---------------------
# FEATURE ENGINEERING
# ---------------------

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    # Standard fixes & type conversions
    df = df.copy()
    # fix grade_subgrade -> grade and subgrade numeric
    if 'grade_subgrade' in df.columns:
        # expected like 'B5' or 'A10'
        df['grade'] = df['grade_subgrade'].astype(str).str[0].map({k: i+1 for i,k in enumerate(list('ABCDEFG'))})
        df['subgrade'] = df['grade_subgrade'].astype(str).str[1:].replace('', '0').astype(int)
    # monthly_income from annual if available
    if 'annual_income' in df.columns and 'monthly_income' not in df.columns:
        df['monthly_income'] = df['annual_income'] / 12.0
    # handle simple nulls
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna('MISSING')
        else:
            if df[col].isna().sum() > 0:
                df[col] = df[col].fillna(df[col].median())
    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # ratios
    if 'installment' in df.columns and 'monthly_income' in df.columns:
        df['installment_to_income'] = df['installment'] / (df['monthly_income'] + 1e-9)
    if 'current_balance' in df.columns and 'total_credit_limit' in df.columns:
        df['credit_utilization'] = df['current_balance'] / (df['total_credit_limit'] + 1e-9)
    if 'current_balance' in df.columns and 'annual_income' in df.columns:
        df['balance_to_income'] = df['current_balance'] / (df['annual_income'] + 1e-9)

    # flags
    if 'num_of_delinquencies' in df.columns:
        df['has_delinquency'] = (df['num_of_delinquencies'] > 0).astype(int)
    if 'public_records' in df.columns:
        df['has_public_record'] = (df['public_records'] > 0).astype(int)

    # simple stability score (tuneable)
    use_cols = ['credit_score', 'debt_to_income_ratio', 'num_of_open_accounts', 'num_of_delinquencies']
    if all(c in df.columns for c in use_cols):
        df['stability_score'] = (
            df['credit_score'].fillna(df['credit_score'].median()) * 0.4
            - df['debt_to_income_ratio'].fillna(df['debt_to_income_ratio'].median()) * 100 * 0.2
            + df['num_of_open_accounts'].fillna(0) * 0.1
            - df['num_of_delinquencies'].fillna(0) * 0.3
        )

    # target-agnostic group features
    if 'loan_purpose' in df.columns:
        vc = df['loan_purpose'].value_counts()
        rare = vc[vc < 5000].index
        df['loan_purpose_clean'] = df['loan_purpose'].replace(rare, 'Other')

    return df


# ---------------------
# ENCODING
# ---------------------

def fit_target_encoder(X_train, y_train, categorical_cols: List[str]):
    # CatBoostEncoder is robust to target leakage when used with OOF; we'll use it in OOF pipeline
    enc = ce.CatBoostEncoder(cols=categorical_cols, random_state=SEED)
    enc.fit(X_train, y_train)
    return enc


# ---------------------
# MODEL TRAINING: single function to produce OOF preds
# ---------------------

def get_oof_preds(model_name: str, model, X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame,
                  categorical_cols: List[str]=None, n_splits=NFOLD, seed=SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Return (oof_train_preds, test_preds_avg)"""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        print(f"{model_name} - Fold {fold+1}/{n_splits}")
        X_tr, X_va = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy()
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        # Target/Category encoding fit on TR only to avoid leakage
        if categorical_cols:
            enc = ce.CatBoostEncoder(cols=categorical_cols, random_state=SEED)
            X_tr[categorical_cols] = enc.fit_transform(X_tr[categorical_cols], y_tr)
            X_va[categorical_cols] = enc.transform(X_va[categorical_cols])
            X_test_enc = X_test.copy()
            X_test_enc[categorical_cols] = enc.transform(X_test_enc[categorical_cols])
        else:
            X_test_enc = X_test.copy()

        # optional scaling for linear models
        if hasattr(model, 'fit') and isinstance(model, Pipeline):
            model.fit(X_tr, y_tr)
            oof[va_idx] = model.predict_proba(X_va)[:, 1]
            test_preds += model.predict_proba(X_test_enc)[:, 1] / n_splits
        else:
            # sklearn-like API
            model.fit(X_tr, y_tr)
            oof[va_idx] = model.predict_proba(X_va)[:, 1]
            test_preds += model.predict_proba(X_test_enc)[:, 1] / n_splits

        fold_auc = roc_auc_score(y_va, oof[va_idx])
        print(f"Fold {fold+1} AUC: {fold_auc:.5f}")
        gc.collect()

    full_auc = roc_auc_score(y, oof)
    print(f"OOF AUC for {model_name}: {full_auc:.5f}")
    return oof, test_preds


# ---------------------
# MODEL FACTORIES
# ---------------------

def make_xgb(params=None):
    if params is None:
        params = {
            'use_label_encoder': False,
            'eval_metric': 'logloss',
            'tree_method': 'hist',
            'random_state': SEED,
            'n_estimators': 1000,
            'learning_rate': 0.05,
            'max_depth': 6,
            'subsample': 0.8,
            'colsample_bytree': 0.7,
        }
    return xgb.XGBClassifier(**params)


def make_lgb(params=None):
    if params is None:
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'n_estimators': 2000,
            'learning_rate': 0.03,
            'num_leaves': 64,
            'colsample_bytree': 0.7,
            'subsample': 0.8,
            'random_state': SEED,
            'n_jobs': -1,
        }
    return lgb.LGBMClassifier(**params)


def make_cat(params=None):
    if params is None:
        params = {
            'iterations': 1000,
            'learning_rate': 0.03,
            'depth': 6,
            'loss_function': 'Logloss',
            'random_seed': SEED,
            'verbose': 100,
            'early_stopping_rounds': 100,
        }
    return CatBoostClassifier(**params)


# ---------------------
# BLENDING OPTIMIZER
# ---------------------

def optimize_weights(preds: List[np.ndarray], y_true: np.ndarray) -> np.ndarray:
    k = len(preds)
    preds = np.vstack(preds)

    def obj(w):
        w = np.array(w)
        w = w / w.sum()
        blended = np.dot(w, preds)
        return -roc_auc_score(y_true, blended)

    x0 = np.array([1.0/k]*k)
    bounds = [(0, 1)]*k
    cons = ({'type': 'eq', 'fun': lambda w: 1 - sum(w)})
    res = minimize(obj, x0, bounds=bounds, constraints=cons)
    w = res.x
    w = w / w.sum()
    print("Optimized weights:", w)
    return w


# ---------------------
# FULL PIPELINE RUN
# ---------------------

def run_full_pipeline(paths=PATHS):
    train, test, loan_ds = load_data(paths)
    print('Train shape', train.shape, 'Test shape', test.shape)

    # Keep id & target aside
    train_id = train[IDCOL].copy() if IDCOL in train.columns else None
    test_id = test[IDCOL].copy() if IDCOL in test.columns else None

    y = train[TARGET]
    X = train.drop([TARGET], axis=1)

    # basic clean
    X = basic_clean(X)
    test = basic_clean(test)

    # optional: augment features using loan_ds (aggregation features)
    if loan_ds is not None:
        loan_ds = basic_clean(loan_ds)
        loan_ds = add_engineered_features(loan_ds)
        # example: mean credit_score by grade
        if 'grade' in loan_ds.columns:
            agg = loan_ds.groupby('grade')['credit_score'].agg(['mean', 'median']).reset_index()
            agg.columns = ['grade', 'credit_score_mean_ds', 'credit_score_median_ds']
            X = X.merge(agg, how='left', on='grade')
            test = test.merge(agg, how='left', on='grade')

    # add engineered features
    X = add_engineered_features(X)
    test = add_engineered_features(test)

    # identify categorical cols
    categorical_cols = [c for c in X.columns if X[c].dtype == object]

    # drop ID columns if present
    if IDCOL in X.columns:
        X = X.drop(IDCOL, axis=1)
    if IDCOL in test.columns:
        test = test.drop(IDCOL, axis=1)

    # reduce memory
    X = reduce_mem(X)
    test = reduce_mem(test)

    # convert categoricals to strings for encoders
    for c in categorical_cols:
        X[c] = X[c].astype(str)
        test[c] = test[c].astype(str)

    # A smaller selected feature list can be used to speed things up
    FEATURES = [c for c in X.columns if c not in [TARGET]]
    print("Num features:", len(FEATURES))

    # MODEL ZOO: build list of (name, model)
    models = [
        ("lgbm", make_lgb()),
        ("xgb", make_xgb()),
        ("cat", make_cat()),
        # add variations (different seeds / depths) for diversity
        ("lgbm_shallow", make_lgb({'n_estimators':1500,'learning_rate':0.05,'num_leaves':31})),
    ]

    oof_dict = {}
    test_preds_dict = {}

    for name, mdl in models:
        oof, test_pred = get_oof_preds(name, mdl, X[FEATURES], y, test[FEATURES], categorical_cols=categorical_cols)
        oof_dict[name] = oof
        test_preds_dict[name] = test_pred

    # stacking dataset
    stack_X = pd.DataFrame({k: v for k, v in oof_dict.items()})

    # meta-learner
    print('Training meta-learner (LogisticRegression)')
    meta = LogisticRegression(max_iter=2000)
    meta.fit(stack_X, y)

    # meta-test preds
    stack_test = pd.DataFrame({k: v for k, v in test_preds_dict.items()})
    meta_test_pred = meta.predict_proba(stack_test)[:, 1]

    # blending: include top individual models + meta
    preds_for_blend = [test_preds_dict[k] for k in test_preds_dict.keys()]
    preds_for_blend.append(meta_test_pred)
    # we need oof arrays for optimize_weights -> use oof arrays aligned
    oof_for_blend = [oof_dict[k] for k in oof_dict.keys()]
    oof_for_blend.append(meta.predict_proba(stack_X)[:, 1])

    weights = optimize_weights(oof_for_blend, y.values)
    final_blend = np.zeros_like(preds_for_blend[0])
    for w, p in zip(weights, preds_for_blend):
        final_blend += w * p

    # prepare submission
    submission = pd.DataFrame({IDCOL: test_id if test_id is not None else np.arange(len(final_blend)),
                               TARGET: final_blend})
    submission.to_csv(paths['submission_csv'], index=False)
    print('Saved submission to', paths['submission_csv'])

    return {
        'oof': oof_dict,
        'test_preds': test_preds_dict,
        'meta_test_pred': meta_test_pred,
        'final_blend': final_blend,
        'weights': weights
    }


# ---------------------
# ENTRYPOINT
# ---------------------
if __name__ == '__main__':
    set_seed(SEED)
    os.makedirs('/mnt/data', exist_ok=True)
    res = run_full_pipeline(PATHS)
    print('Done')

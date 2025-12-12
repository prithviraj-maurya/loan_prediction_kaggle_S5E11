# src/train.py
import argparse
import joblib
import pandas as pd
import numpy as np
from sklearn import metrics
from sklearn import preprocessing
from sklearn.feature_selection import SelectFromModel
import category_encoders as ce
import warnings
warnings.filterwarnings("ignore")

import model_dispatcher
import config
from contants import TARGET, IDCOL, numerical_cols


def prepare_submission(df, predictions, model, fold):
    submission = pd.DataFrame()
    submission[IDCOL] = df[IDCOL]
    submission[TARGET] = predictions
    submission.to_csv(f"../outputs/submission_{model}_{fold}.csv", index=False)

def run(fold, model):
    df = pd.read_csv(config.TRAINING_FILE)
    test = pd.read_csv(config.TESTING_FILE)

    # ========= Feature Engineering ============
    pf = preprocessing.PolynomialFeatures(degree=2, include_bias=False)
    pf.fit(df[numerical_cols])
    poly_feats = pf.transform(df[numerical_cols])
    num_feats = poly_feats.shape[1]
    df_transformed = pd.DataFrame(poly_feats, columns=[f"poly_{i}" for i in range(num_feats)])
    df = pd.concat([df, df_transformed], axis=1)
    poly_feats_test = pf.transform(test[numerical_cols])
    num_feats_test = poly_feats_test.shape[1]
    df_transformed_test = pd.DataFrame(poly_feats_test, columns=[f"poly_{i}" for i in range(num_feats_test)])
    test = pd.concat([test, df_transformed_test], axis=1)

    if 'annual_income' in df.columns and 'monthly_income' not in df.columns:
        df['monthly_income'] = df['annual_income'] / 12
        test['monthly_income'] = test['annual_income'] / 12

    # apply binning on annual_income and loan_amount
    df['annual_income_bin'] = pd.cut(df['annual_income'], bins=10_000, labels=False)
    test['annual_income_bin'] = pd.cut(test['annual_income'], bins=10_000, labels=False)
    df['loan_amount_bin'] = pd.cut(df['loan_amount'], bins=10_000, labels=False)
    test['loan_amount_bin'] = pd.cut(test['loan_amount'], bins=10_000, labels=False)

    # apply log transformation on annual_income and loan_amount
    df['annual_income_log'] = np.log1p(df['annual_income'])
    test['annual_income_log'] = np.log1p(test['annual_income'])
    df['loan_amount_log'] = np.log1p(df['loan_amount'])
    test['loan_amount_log'] = np.log1p(test['loan_amount'])

    df['annual_income_log_bin'] = pd.qcut(df['annual_income_log'], q=10_000, duplicates='drop', labels=False)
    test['annual_income_log_bin'] = pd.qcut(test['annual_income_log'], q=10_000, duplicates='drop', labels=False)
    df['loan_amount_log_bin'] = pd.qcut(df['loan_amount_log'], q=10_000, duplicates='drop', labels=False)
    test['loan_amount_log_bin'] = pd.qcut(test['loan_amount_log'], q=10_000, duplicates='drop', labels=False)

    # =========================================
    features = [f for f in df.columns if f not in ("id", TARGET, "kfold")]
    num_cols = [col for col in features if df[col].dtype in ("int64", "float64")]
    cat_cols = [col for col in features if col not in num_cols]
    df["label"] = df[TARGET]
    # fill all NaN values with NONE
    for col in cat_cols:
        df[col] = df[col].astype(str).fillna("NONE")
        test[col] = test[col].astype(str).fillna("NONE")
    train_df = df[df.kfold != fold].reset_index(drop=True)
    valid_df = df[df.kfold == fold].reset_index(drop=True)

    # =========== Encode categorical features ============
    encoder = ce.CatBoostEncoder(cols=cat_cols, random_state=42)
    encoder.fit(train_df[cat_cols], train_df.label)
    train_df[cat_cols] = encoder.transform(train_df[cat_cols])
    valid_df[cat_cols] = encoder.transform(valid_df[cat_cols])
    test[cat_cols] = encoder.transform(test[cat_cols])

    x_train = train_df[features].values
    y_train = train_df.label.values
    x_valid = valid_df[features].values
    y_valid = valid_df.label.values
    clf = model_dispatcher.MODEL_DISPATCHER[model]

    # Feature selector
    # sfm = SelectFromModel(clf)
    # X_transformed = sfm.fit_transform(x_train, y_train)
    # support = sfm.get_support()
    # print([x for x, y in zip(features, support) if y == True])

    # ============= Fit the model ============
    clf.fit(x_train, y_train, eval_set=[(x_valid, y_valid)])
    preds = clf.predict_proba(x_valid)[:, 1]
    auc = metrics.roc_auc_score(y_valid, preds, multi_class='ovr')
    print(f"Fold={fold}, AUC={auc}")
    joblib.dump(clf, f"{config.MODEL_OUTPUT}/dt_{fold}.bin")

    # ============= Prepare submission ============
    test_preds = clf.predict_proba(test[features].values)[:, 1]
    prepare_submission(test, test_preds, model, fold)
    return auc

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=False)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--results", type=str, required=False)
    args = parser.parse_args()
    if args.fold is not None:
        run(args.fold, args.model)
    else:
        fold_scores = []
        for fold in range(5):
            fold_score = run(fold, args.model)
            fold_scores.append(fold_score)
            # put all fold, score, model into and results.csv file
            if args.results:
                with open(f"{config.RESULTS_OUTPUT}/results.csv", "a") as f:
                    f.write(f"{args.model},{fold},{fold_score}\n")
        print(f"Model={args.model}, Average AUC={sum(fold_scores)/len(fold_scores)}")
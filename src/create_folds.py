# src/create_folds.py
import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn import model_selection
from contants import TARGET, numerical_cols, categorical_cols, target_col


def create_folds(data):
    data["kfold"] = -1
    data = data.sample(frac=1).reset_index(drop=True)
    y = data[TARGET].values
    kf = model_selection.StratifiedKFold(n_splits=5)
    for fold, (train_idx, val_idx) in enumerate(kf.split(X=data, y=y)):
        data.loc[val_idx, "kfold"] = fold
    return data


if __name__ == "__main__":
    train = pd.read_csv("../inputs/train.csv").drop("id", axis=1)
    test = pd.read_csv("../inputs/test.csv").drop("id", axis=1)
    sample = pd.read_csv("../inputs/sample_submission.csv")
    org_data = pd.read_csv("../inputs/loan_dataset.csv")[numerical_cols + categorical_cols + target_col]
    complete_train = pd.concat([train, org_data])
    print(f"Train: {train.shape}")
    print(f"Test: {test.shape}")
    print(f"Org data: {org_data.shape}")
    print(f"Combined train data: {complete_train.shape}")
    complete_train.to_csv("../inputs/train_combined.csv", index=False)
    data_folds = create_folds(complete_train)
    data_folds.to_csv("../inputs/train_folds.csv", index=False)
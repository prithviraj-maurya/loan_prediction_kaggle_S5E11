
from sklearn import tree
from sklearn import ensemble
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgbm

MODEL_DISPATCHER = {
    "lr": LogisticRegression(n_jobs=-1, random_state=42),
    "decision_tree": tree.DecisionTreeClassifier(criterion="gini", random_state=42),
    "decision_tree_gini": tree.DecisionTreeClassifier(criterion="gini", random_state=42),
    "decision_tree_entropy": tree.DecisionTreeClassifier(criterion="entropy", random_state=42),
    "rf": ensemble.RandomForestClassifier(n_jobs=-1, random_state=42),
    "xgb": xgb.XGBClassifier(n_jobs=-1, random_state=42),
    "lgbm": lgbm.LGBMClassifier(
        objective="binary",
        metric="auc",
        n_estimators=7_500,
        learning_rate=0.01,
        max_depth=4,
        subsample=0.5,
        colsample_bytree=0.2,
        lambda_l2=15.0,
        lambda_l1=10.0,
        random_state=42,
        verbosity=-1,
        random_seed=42,
    ),
}

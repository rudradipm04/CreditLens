"""Train, evaluate and export the credit-risk model.

Run:  python train.py
Outputs go to ./models  (model files + metrics.json used by the app).
"""
import json, warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, accuracy_score,
                             roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core.features import clean, engineer, LABELS, GRADES

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
OUT = ROOT / "models"
OUT.mkdir(exist_ok=True)
SEED = 42

# ---------------------------------------------------------------- 1. data
raw = pd.read_csv(ROOT / "data" / "credit_risk_dataset.csv")
df, report = clean(raw)
print("Cleaning:", report)

train_val, test = train_test_split(df, test_size=0.20, stratify=df.loan_status, random_state=SEED)
train, val = train_test_split(train_val, test_size=0.15, stratify=train_val.loan_status, random_state=SEED)

# interest-rate imputation learned on TRAIN only
grade_rate_median = train.groupby("loan_grade").loan_int_rate.median().to_dict()
X_tr, X_va, X_te = (engineer(d, grade_rate_median) for d in (train, val, test))
y_tr, y_va, y_te = train.loan_status.values, val.loan_status.values, test.loan_status.values
X_trv = pd.concat([X_tr, X_va]); y_trv = np.concatenate([y_tr, y_va])
feature_names = list(X_tr.columns)
pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()
print(f"Train {len(train)}  Val {len(val)}  Test {len(test)}  | imbalance {pos_weight:.2f}:1")

# ------------------------------------------------- 2. model comparison
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
candidates = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "Random Forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
    "XGBoost": xgb.XGBClassifier(n_estimators=300, learning_rate=0.08, max_depth=5, subsample=0.9, colsample_bytree=0.9,
                                 scale_pos_weight=pos_weight, eval_metric="auc", random_state=SEED, n_jobs=-1),
}
comparison = []
for name, m in candidates.items():
    cvs = cross_val_score(m, X_trv, y_trv, cv=cv, scoring="roc_auc")
    m.fit(X_trv, y_trv)
    p = m.predict_proba(X_te)[:, 1]
    # best-F1 threshold chosen on validation-free CV-less shortcut: use 0.5 on weighted models
    pred = (p >= 0.5).astype(int)
    comparison.append({
        "model": name, "cv_auc": cvs.mean(), "cv_std": cvs.std(),
        "test_auc": roc_auc_score(y_te, p), "pr_auc": average_precision_score(y_te, p),
        "recall": recall_score(y_te, pred), "precision": precision_score(y_te, pred),
        "f1": f1_score(y_te, pred)})
    print(f"{name:20s} CV-AUC {cvs.mean():.4f}±{cvs.std():.4f}  test AUC {comparison[-1]['test_auc']:.4f}")

# ------------------------------------------------- 3. tune XGBoost
space = {"max_depth": [3, 4, 5, 6], "learning_rate": [0.03, 0.05, 0.08, 0.1],
         "min_child_weight": [1, 3, 5, 10], "subsample": [0.7, 0.85, 1.0],
         "colsample_bytree": [0.6, 0.8, 1.0], "reg_lambda": [1, 3, 10], "gamma": [0, 0.5, 1]}
search = RandomizedSearchCV(
    xgb.XGBClassifier(n_estimators=250, scale_pos_weight=pos_weight, eval_metric="auc", random_state=SEED, n_jobs=-1),
    space, n_iter=14, scoring="roc_auc", cv=3, random_state=SEED, n_jobs=1)
search.fit(X_tr, y_tr)
best = search.best_params_
print("Best params:", best, f"CV AUC {search.best_score_:.4f}")

final = xgb.XGBClassifier(n_estimators=800, early_stopping_rounds=40, scale_pos_weight=pos_weight,
                          eval_metric="auc", random_state=SEED, n_jobs=-1, **best)
final.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
booster = final.get_booster()
print("Best iteration:", final.best_iteration)

# ------------------------------------------------- 4. calibration (Platt on margin)
def margin(X): return booster.predict(xgb.DMatrix(X), output_margin=True, iteration_range=(0, final.best_iteration + 1))
platt = LogisticRegression(C=1e6).fit(margin(X_va).reshape(-1, 1), y_va)
a, b = float(platt.coef_[0][0]), float(platt.intercept_[0])
pdf = lambda X: 1 / (1 + np.exp(-(a * margin(X) + b)))
p_va, p_te = pdf(X_va), pdf(X_te)

# ------------------------------------------------- 5. decision policy
ths = np.linspace(0.15, 0.7, 111)
f1s = [f1_score(y_va, p_va >= t) for t in ths]
threshold = float(ths[int(np.argmax(f1s))])
band_edges = [0.10, 0.30, threshold]   # Low | Moderate | High | Very high
print(f"Decision threshold {threshold:.2f}")

# trim booster to best iteration so the app uses exactly this model
booster = booster[: final.best_iteration + 1]
booster.save_model(str(OUT / "xgb_model.json"))
joblib.dump({"feature_names": feature_names, "grade_rate_median": grade_rate_median,
             "calib": (a, b), "threshold": threshold, "band_edges": band_edges}, OUT / "credit_model.joblib")

# ------------------------------------------------- 6. final evaluation (TEST set)
pred = (p_te >= threshold).astype(int)
fpr, tpr, _ = roc_curve(y_te, p_te)
prec, rec, _ = precision_recall_curve(y_te, p_te)
cm = confusion_matrix(y_te, pred)
ks = float(np.max(tpr - fpr))
idx = lambda n, k: np.unique(np.linspace(0, n - 1, k).astype(int))
roc_i, pr_i = idx(len(fpr), 120), idx(len(prec), 120)

# calibration curve
bins = pd.qcut(p_te, 10, duplicates="drop")
cal = pd.DataFrame({"p": p_te, "y": y_te, "b": bins}).groupby("b", observed=True).agg(pred=("p", "mean"), obs=("y", "mean")).reset_index(drop=True)

# risk-band validation
band = pd.cut(p_te, [0, *band_edges, 1.0001],
              labels=["Low risk", "Moderate risk", "High risk", "Very high risk"], right=False)
bt = pd.DataFrame({"band": band, "y": y_te}).groupby("band", observed=False).agg(n=("y", "size"), default_rate=("y", "mean")).reset_index()
bt["share"] = bt.n / bt.n.sum()

# global TreeSHAP importance on a test sample
samp = X_te.sample(min(3000, len(X_te)), random_state=SEED)
contrib = booster.predict(xgb.DMatrix(samp), pred_contribs=True)[:, :-1]
imp = pd.Series(np.abs(contrib).mean(0), index=feature_names).sort_values(ascending=False)
importance = [{"feature": k, "label": LABELS.get(k, k), "value": float(v)} for k, v in imp.head(12).items()]

# ------------------------------------------------- 7. EDA aggregates for the dashboard
def rate_by(col, order=None):
    g = df.groupby(col).loan_status.agg(["mean", "size"]).reset_index()
    if order: g[col] = pd.Categorical(g[col], order, ordered=True); g = g.sort_values(col)
    else: g = g.sort_values("mean", ascending=False)
    return [{"name": str(r[col]), "rate": float(r["mean"]), "n": int(r["size"])} for _, r in g.iterrows()]

df2 = df.copy()
df2["age_band"] = pd.cut(df2.person_age, [0, 22, 25, 30, 40, 100], labels=["≤22", "23–25", "26–30", "31–40", "40+"])
df2["income_band"] = pd.qcut(df2.person_income, 5, labels=["Lowest 20%", "Low", "Middle", "High", "Highest 20%"])
df2["burden_band"] = pd.cut(df2.loan_percent_income, [0, .1, .2, .3, 1], labels=["<10%", "10–20%", "20–30%", ">30%"])
def hist(s, bins):
    c, e = np.histogram(s, bins=bins); return {"edges": e.tolist(), "counts": c.tolist()}
num = df[["person_age","person_income","person_emp_length","loan_amnt","loan_int_rate","loan_percent_income","cb_person_cred_hist_length","loan_status"]].copy()
num["loan_int_rate"] = num.loan_int_rate.fillna(num.loan_int_rate.median())
corr = num.corr()["loan_status"].drop("loan_status").sort_values()
eda = {
    "report": report,
    "kpi": {"records": len(df), "default_rate": float(df.loan_status.mean()), "avg_loan": float(df.loan_amnt.mean()),
            "avg_rate": float(df.loan_int_rate.mean()), "avg_income": float(df.person_income.median())},
    "target": {"repaid": int((df.loan_status == 0).sum()), "default": int((df.loan_status == 1).sum())},
    "by_grade": rate_by("loan_grade", GRADES), "by_home": rate_by("person_home_ownership"),
    "by_intent": rate_by("loan_intent"), "by_prior": rate_by("cb_person_default_on_file"),
}
def rate_by_df(d, col):
    g = d.groupby(col, observed=True).loan_status.agg(["mean", "size"]).reset_index()
    return [{"name": str(r[col]), "rate": float(r["mean"]), "n": int(r["size"])} for _, r in g.iterrows()]
eda["by_age"] = rate_by_df(df2, "age_band"); eda["by_income"] = rate_by_df(df2, "income_band")
eda["by_burden"] = rate_by_df(df2, "burden_band")
eda["hist"] = {"loan_amnt": hist(df.loan_amnt, 20), "loan_int_rate": hist(df.loan_int_rate.dropna(), 20),
               "loan_percent_income": hist(df.loan_percent_income, 20)}
eda["corr"] = [{"name": k, "value": float(v)} for k, v in corr.items()]
eda["outliers_raw"] = {"max_age": int(raw.person_age.max()), "max_emp": float(raw.person_emp_length.max()),
                       "max_income": int(raw.person_income.max()), "missing_emp": int(raw.person_emp_length.isna().sum()),
                       "missing_rate": int(raw.loan_int_rate.isna().sum()), "duplicates": int(raw.duplicated().sum())}

metrics = {
    "split": {"train": len(train), "val": len(val), "test": len(test)},
    "comparison": comparison,
    "best_params": {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in best.items()},
    "final": {"auc": roc_auc_score(y_te, p_te), "gini": 2 * roc_auc_score(y_te, p_te) - 1, "ks": ks,
              "pr_auc": average_precision_score(y_te, p_te), "brier": brier_score_loss(y_te, p_te),
              "accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred),
              "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred), "threshold": threshold},
    "cm": cm.tolist(),
    "roc": {"fpr": fpr[roc_i].tolist(), "tpr": tpr[roc_i].tolist()},
    "pr": {"precision": prec[pr_i].tolist(), "recall": rec[pr_i].tolist()},
    "calibration": cal.to_dict("list"),
    "bands": bt.to_dict("records"),
    "importance": importance,
    "eda": eda,
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
print(json.dumps(metrics["final"], indent=1))
print(bt)
print("Saved to", OUT)

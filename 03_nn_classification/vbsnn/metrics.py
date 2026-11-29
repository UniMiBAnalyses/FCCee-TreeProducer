"""Numerical summaries of an evaluation record (all with physical weights unless stated)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


def weighted_cm(y_true, y_pred, n: int, w=None) -> np.ndarray:
    """Confusion matrix with fixed labels 0..n-1 (rows = true, columns = predicted)."""
    return confusion_matrix(y_true, y_pred, labels=list(range(n)), sample_weight=w)


def safe_auc(y, score, w=None) -> float:
    try:
        return float(roc_auc_score(y, score, sample_weight=w))
    except ValueError:
        return float("nan")


def roc_points(y, score, w=None):
    fpr, tpr, thr = roc_curve(y, score, sample_weight=w)
    return fpr, tpr, thr


def threshold_scan(y_true, score, w, n_points: int = 300) -> pd.DataFrame:
    """Signal efficiency, background rejection and purity of the cut score >= t."""
    y_true, score, w = np.asarray(y_true).ravel(), np.asarray(score).ravel(), np.asarray(w).ravel()
    sig = y_true == 1
    w_sig, w_bkg = w[sig].sum(), w[~sig].sum()
    rows = []
    for t in np.linspace(0.0, 1.0, n_points):
        sel = score >= t
        tp, fp = w[sig & sel].sum(), w[~sig & sel].sum()
        rows.append({"threshold": t,
                     "signal_efficiency": tp / w_sig if w_sig > 0 else np.nan,
                     "bkg_rejection": 1.0 - fp / w_bkg if w_bkg > 0 else np.nan,
                     "purity": tp / (tp + fp) if tp + fp > 0 else np.nan,
                     "signal_yield": tp, "bkg_yield": fp,
                     "s_over_sqrt_b": tp / np.sqrt(fp) if fp > 0 else np.nan})
    return pd.DataFrame(rows)


def region_table(rec: dict, w) -> pd.DataFrame:
    """Yield of every true class (rows) in every predicted region (columns) of the cascade."""
    n = len(rec["class_names"])
    cm = weighted_cm(rec["y_class"], rec["class_final"], n, w)
    raw = weighted_cm(rec["y_class"], rec["class_final"], n)
    df = pd.DataFrame(cm, index=rec["class_names"], columns=[f"region_{c}" for c in rec["class_names"]])
    df_raw = pd.DataFrame(raw, index=rec["class_names"], columns=[f"nmc_region_{c}" for c in rec["class_names"]])
    return pd.concat([df, df_raw], axis=1)


def purity_efficiency(y_true, y_pred, n: int, w, names: Sequence[str]) -> pd.DataFrame:
    cm = weighted_cm(y_true, y_pred, n, w)
    rows = []
    for i, name in enumerate(names):
        pred, true = cm[:, i].sum(), cm[i, :].sum()
        rows.append({"class": name, "true_yield": true, "predicted_yield": pred, "correct_yield": cm[i, i],
                     "efficiency": cm[i, i] / true if true > 0 else np.nan,
                     "purity": cm[i, i] / pred if pred > 0 else np.nan})
    return pd.DataFrame(rows)


def overtraining_ks(train: dict, test: dict, columns: dict[str, str]) -> pd.DataFrame:
    """Kolmogorov-Smirnov compatibility (unweighted) of train and test score distributions per true class."""
    rows = []
    for score_name, getter in columns.items():
        s_tr, s_te = getter(train), getter(test)
        for c, cname in enumerate(train["class_names"]):
            a, b = s_tr[train["y_class"] == c], s_te[test["y_class"] == c]
            if len(a) < 2 or len(b) < 2:
                continue
            res = ks_2samp(a, b)
            rows.append({"score": score_name, "true_class": cname, "n_train": len(a), "n_test": len(b),
                         "ks_statistic": float(res.statistic), "p_value": float(res.pvalue)})
    return pd.DataFrame(rows)


def univariate_ranking(X, names, y_sb, y_class, w, signal_names) -> pd.DataFrame:
    """AUC of every single feature for S/B and (signal events only) for each channel one-vs-rest.

    Both AUC -> 0 and AUC -> 1 are informative: the ranking uses max |AUC - 0.5|.
    """
    out = {"feature": list(names)}
    out["sb_auc"] = [safe_auc(y_sb, X[:, j], w) for j in range(X.shape[1])]
    sig = y_sb == 1
    for c, name in enumerate(signal_names):
        yc = (y_class[sig] == c).astype(int)
        out[f"{name}_auc"] = [safe_auc(yc, X[sig, j], w[sig]) for j in range(X.shape[1])]
    df = pd.DataFrame(out)
    aucs = df[[c for c in df.columns if c.endswith("_auc")]].to_numpy(float)
    df["max_discriminating_power"] = np.nanmax(np.abs(aucs - 0.5), axis=1)
    return df.sort_values("max_discriminating_power", ascending=False).reset_index(drop=True)

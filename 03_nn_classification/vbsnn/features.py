"""
Feature engineering applied to the raw ROOT branches before standardisation.

The transformations are chosen from the branch names, with the (case-insensitive)
prefixes / exact names of the ``feature_engineering`` block of the configuration:

* angle_prefixes   (default phi*)          -> replaced by sin, cos (appended at the end);
* pid_prefixes     (default pdg*)          -> replaced by charge and one-hot flavour (is_e, is_mu, is_tau);
* sqrt_prefixes    (default deta*, dr*)    -> sqrt(|x|), softens the tails;
* momentum         (default pt*)           -> pT / scale (beam energy);
* mass             (default m, m_*, ...)   -> m / scale (sqrt(s));
* cos_prefixes     (default dphi*)         -> cos(x);
* missing values (NaN, inf, sentinels)     -> extra input has_full_reco (0 if the event has missing
                                              values, e.g. failed reconstruction), entries replaced by
                                              the column mean.

The column order produced here is the input order of the networks: the same
function (and configuration) must be used for training and for inference.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def _match(name: str, prefixes=(), names=()) -> bool:
    c = name.lower()
    return any(c.startswith(p.lower()) for p in prefixes) or c in {n.lower() for n in names}


def mark_missing(df: pd.DataFrame, fe_cfg: dict) -> pd.DataFrame:
    """Turn +-inf and the sentinel values of missing_values into NaN."""
    df = df.replace([np.inf, -np.inf], np.nan)
    sentinels = fe_cfg.get("missing_values") or []
    return df.replace(sentinels, np.nan) if sentinels else df


def resolve_missing_reconstruction(df_raw: pd.DataFrame, fe_cfg: dict) -> bool:
    """missing_reconstruction = "auto": on only if the input has missing values."""
    opt = fe_cfg.get("missing_reconstruction", "auto")
    if opt == "auto":
        n_missing = int(mark_missing(df_raw, fe_cfg).isna().any(axis=1).sum())
        if n_missing:
            print(f"[features] {n_missing} events with missing values: has_full_reco input added")
        return n_missing > 0
    return bool(opt)


def engineer_features(df: pd.DataFrame, fe_cfg: dict, missing_reconstruction: bool,
                      fill_values: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Transformed features and the values used to fill missing entries (empty if not used)."""
    df = mark_missing(df, fe_cfg)

    angle_cols = [c for c in df.columns if _match(c, fe_cfg["angle_prefixes"])]
    for col in angle_cols:
        phi = (df[col].to_numpy() + np.pi) % (2 * np.pi) - np.pi
        df[f"{col}_sin"] = np.sin(phi)
        df[f"{col}_cos"] = np.cos(phi)
    df = df.drop(columns=angle_cols)

    # PDG id is a category, not a number: charge (leptons: pdgId > 0 -> charge -1) and flavour
    pid_cols = [c for c in df.columns if _match(c, fe_cfg["pid_prefixes"])]
    for col in pid_cols:
        suffix = col[len(next(p for p in fe_cfg["pid_prefixes"] if col.lower().startswith(p.lower()))):]
        abs_pdg = df[col].abs()
        df[f"charge{suffix}"] = -np.sign(df[col]).astype(np.float32)
        df[f"is_e{suffix}"] = (abs_pdg == 11).astype(np.float32)
        df[f"is_mu{suffix}"] = (abs_pdg == 13).astype(np.float32)
        df[f"is_tau{suffix}"] = (abs_pdg == 15).astype(np.float32)
    df = df.drop(columns=pid_cols)

    mom, mass = fe_cfg["momentum"], fe_cfg["mass"]
    for col in df.columns:
        if _match(col, fe_cfg["sqrt_prefixes"]):
            df[col] = np.sqrt(np.abs(df[col]))
        if _match(col, mom["prefixes"], mom["names"]):
            df[col] = df[col] / mom["scale"]
        elif _match(col, mass["prefixes"], mass["names"]):
            df[col] = df[col] / mass["scale"]
        if _match(col, fe_cfg["cos_prefixes"]):
            df[col] = np.cos(df[col])

    if missing_reconstruction:
        return _handle_missing_reconstruction(df, fill_values)
    return df, {}


def _handle_missing_reconstruction(df: pd.DataFrame, fill_values: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Flag events with NaN features (has_full_reco = 0) and impute NaN with the column mean.

    The means are computed on the training input and saved with the network; when it is
    applied to another sample the saved values (fill_values) are used, not that sample's means.

    In a fully visible final state (e.g. 6 charged leptons, no neutrinos) the pairing can
    fail only for background events, so the flag itself is a discriminating variable;
    the imputed value carries no information.
    """
    cols = list(df.select_dtypes(include=[np.number]).columns)
    if fill_values is None:
        fill_values = {c: float(df[c].mean()) for c in cols}
    missing = df[cols].isna().any(axis=1)
    df["has_full_reco"] = (~missing).astype(np.float32)
    if missing.any():
        nan_cols = [c for c in cols if df[c].isna().any()]
        print(f"[features] {int(missing.sum())} events ({100 * missing.mean():.2f}%) with missing values: "
              f"{len(nan_cols)} columns filled with the training mean")
        df = df.fillna({c: fill_values[c] for c in nan_cols})
    return df, fill_values


def build_feature_matrix(df_raw: pd.DataFrame, branches: Sequence[str], fe_cfg: dict,
                         missing_reconstruction: bool | None = None, fill_values: dict | None = None):
    """
    Feature matrix (float32), feature names, missing-value treatment used and fill values.

    For training leave missing_reconstruction / fill_values as None ("auto" looks at the data,
    the fill values are the column means); for inference pass the values saved with the network
    (features.json) to reproduce its inputs exactly.
    """
    missing = [b for b in branches if b not in df_raw.columns]
    if missing:
        raise KeyError(f"branches missing from the input: {missing}")
    df_in = df_raw.loc[:, list(branches)]
    if missing_reconstruction is None:
        missing_reconstruction = resolve_missing_reconstruction(df_in, fe_cfg)
    df, fill_values = engineer_features(df_in, fe_cfg, missing_reconstruction, fill_values)
    X = df.to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        n_bad = int((~np.isfinite(X)).sum())
        raise ValueError(f"{n_bad} missing/non-finite feature values with missing_reconstruction = false")
    return X, list(df.columns), missing_reconstruction, fill_values

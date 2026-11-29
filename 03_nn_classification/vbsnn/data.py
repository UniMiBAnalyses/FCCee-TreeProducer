"""Input loading, train/val/test split, event weights and feature scaling."""
from __future__ import annotations

import fnmatch
import json
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import uproot
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ----------------------------------------------------------------------------------------------
# ROOT input
# ----------------------------------------------------------------------------------------------
def load_root(files: Sequence[str], tree: str, branches: Sequence[str],
              chunk_size: int = 250000, max_entries: int | None = None) -> pd.DataFrame:
    """Read the requested branches of all files into one DataFrame (in chunks, to limit memory)."""
    branches = list(dict.fromkeys(branches))
    frames = []
    for path in files:
        print(f"[data] reading {path}:{tree}")
        for chunk in uproot.iterate(f"{path}:{tree}", expressions=branches, step_size=chunk_size,
                                    entry_stop=max_entries, library="pd"):
            frames.append(chunk)
    if not frames:
        raise ValueError(f"no events read from {list(files)}")
    df = pd.concat(frames, axis=0, ignore_index=True)
    print(f"[data] {len(df)} events, {df.shape[1]} branches")
    return df


def _is_flat_numeric(branch) -> bool:
    interp = branch.interpretation
    return isinstance(interp, uproot.interpretation.numerical.AsDtype) and interp.inner_shape == () \
        and interp.from_dtype.kind in "biuf"


def list_branches(files: Sequence[str], tree: str) -> list[str]:
    """Flat numeric branches present in every file (order of the first file).

    Jagged, string and object branches cannot be network inputs and are skipped.
    """
    common, skipped = None, set()
    for path in files:
        with uproot.open(path) as f:
            t = f[tree]
            if hasattr(t, "branches"):                      # TTree
                names = [b.name for b in t.branches if _is_flat_numeric(b)]
                skipped |= {b.name for b in t.branches if not _is_flat_numeric(b)}
            else:                                           # RNTuple: decide from the first entries
                first = t.arrays(entry_stop=min(10, t.num_entries), library="np")
                names = [k for k, v in first.items() if v.dtype.kind in "biuf" and v.ndim == 1]
                skipped |= set(first) - set(names)
        common = names if common is None else [n for n in common if n in names]
    if skipped:
        print(f"[data] non-numeric or jagged branches skipped: {sorted(skipped)}")
    return common or []


def select_branches(available: Sequence[str], exclude: Sequence[str]) -> list[str]:
    """available minus the branches matching any exclude pattern (exact name or shell-style pattern)."""
    out = [b for b in available if not any(fnmatch.fnmatchcase(b, p) for p in exclude)]
    if not out:
        raise ValueError("no input variable left after exclude_branches")
    return out


# ----------------------------------------------------------------------------------------------
# split
# ----------------------------------------------------------------------------------------------
def make_split(kind: np.ndarray, test_size: float, val_size: float, random_state: int) -> dict[str, np.ndarray]:
    """Stratified split of the event indices (val_size is a fraction of the full sample)."""
    idx = np.arange(len(kind))
    idx_trval, idx_test = train_test_split(idx, test_size=test_size, random_state=random_state, stratify=kind)
    idx_train, idx_val = train_test_split(idx_trval, test_size=val_size / (1.0 - test_size),
                                          random_state=random_state, stratify=kind[idx_trval])
    return {"train": np.sort(idx_train), "val": np.sort(idx_val), "test": np.sort(idx_test)}


def save_split(split: dict[str, np.ndarray], n_events: int, path: str | Path) -> None:
    np.savez_compressed(path, n_events=n_events, **split)


def load_split(path: str | Path, n_events: int) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        if int(f["n_events"]) != n_events:
            raise ValueError(f"split file {path} was made for {int(f['n_events'])} events, input has {n_events}")
        return {k: f[k] for k in ("train", "val", "test")}


# ----------------------------------------------------------------------------------------------
# weights
# ----------------------------------------------------------------------------------------------
def normalize_weights(w: np.ndarray, y: np.ndarray | None = None, mode: str = "per_class",
                      alpha: float = 0.5, class_multipliers: dict | None = None) -> np.ndarray:
    """
    Normalisation of the physical weights used in the loss.

    * ``none``                : unchanged;
    * ``sum_to_one``          : total sum 1;
    * ``mean_one``            : mean 1;
    * ``per_class``           : every class (label y) sums to 1 -> classes equally important;
    * ``per_class_sublinear`` : every class sums to N_class**alpha (alpha=0 -> per_class,
                                alpha=1 -> each class sums to its number of events).
    ``class_multipliers`` {class: factor} multiplies the weights of a class afterwards.
    """
    w = np.asarray(w, dtype=np.float64)
    if mode == "none":
        out = w.copy()
    elif mode == "sum_to_one":
        out = w / w.sum() if w.sum() > 0 else w.copy()
    elif mode == "mean_one":
        out = w / w.mean() if w.mean() > 0 else w.copy()
    elif mode in ("per_class", "per_class_sublinear"):
        if y is None:
            raise ValueError(f"mode '{mode}' needs the class labels")
        y = np.asarray(y)
        out = np.zeros_like(w)
        for cls in np.unique(y):
            m = y == cls
            s = w[m].sum()
            if s > 0:
                target = 1.0 if mode == "per_class" else m.sum() ** alpha
                out[m] = w[m] * target / s
    else:
        raise ValueError(f"unknown weight normalisation '{mode}'")
    if class_multipliers:
        for cls, factor in class_multipliers.items():
            out[np.asarray(y) == int(cls)] *= float(factor)
    return out


def physical_weights(w_raw: np.ndarray, luminosity_pb: float, n_norm: int) -> np.ndarray:
    """Expected yield of each event at the given luminosity: w * L / N."""
    return np.asarray(w_raw, dtype=np.float64) * float(luminosity_pb) / float(n_norm)


def bootstrap_indices(y: np.ndarray, random_state: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Resample every class (with replacement) to the size of the largest one.

    Returns the selected positions and a weight factor N_class / N_target per selected
    event, which keeps the total weight of each class unchanged.
    """
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)
    target = counts.max()
    pos, factor = [], []
    for cls, n in zip(classes, counts):
        members = np.flatnonzero(y == cls)
        pos.append(rng.choice(members, size=target, replace=True))
        factor.append(np.full(target, n / target))
    pos, factor = np.concatenate(pos), np.concatenate(factor)
    perm = rng.permutation(len(pos))
    print(f"[bootstrap] every class resampled to {target} events")
    return pos[perm], factor[perm]


# ----------------------------------------------------------------------------------------------
# scaler
# ----------------------------------------------------------------------------------------------
def fit_scaler(X: np.ndarray) -> StandardScaler:
    return StandardScaler().fit(X)


def save_scaler(scaler: StandardScaler, feature_names: Sequence[str], directory: str | Path) -> None:
    directory = Path(directory)
    joblib.dump(scaler, directory / "scaler.pkl")
    (directory / "scaler.json").write_text(json.dumps({
        "features": list(feature_names),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    }, indent=1))


def load_scaler(path: str | Path) -> StandardScaler:
    """Load the scaler saved with a network (scaler.pkl)."""
    scaler = joblib.load(path)
    if not hasattr(scaler, "transform") or not hasattr(scaler, "n_features_in_"):
        raise TypeError(f"{path} does not contain a fitted scaler")
    return scaler

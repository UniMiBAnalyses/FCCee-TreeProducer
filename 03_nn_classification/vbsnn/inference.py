"""
Network predictions, cascade decision and the *evaluation record*.

An evaluation record is a plain ``.npz`` file with one entry per event and all the
information needed to redo any plot or datacard without the networks:

    kind_events      generator-level process code (label branch)
    weights_raw      raw MC weight (weight branch)
    y_sb             1 = VBS signal, 0 = background
    y_class          true class: 0..n_signals-1 = signal channel, n_signals = background
    sb_scores        output of the sb network                         (if present)
    probs            outputs of the multi network, shape (N, n_out)   (if present)
    class_native     argmax of the multi network                      (if present)
    class_final      cascade decision (= predicted region), bkg = n_signals
    phys_norm_events N used for the physical yields  w * L / N
    + metadata: signal_names, class_names, multi_has_bkg_output, sb_threshold,
      apply_sb_cut, luminosity_pb, sample_name, subset
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .data import physical_weights

ARRAY_KEYS = ("kind_events", "weights_raw", "y_sb", "y_class", "sb_scores", "probs", "class_native", "class_final")


def predict(model, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    out = model.predict(X, batch_size=batch_size, verbose=0)
    if isinstance(out, dict):
        out = next(iter(out.values()))
    return np.asarray(out)


def cascade(sb_scores, probs, n_signals: int, apply_sb_cut: bool, threshold: float):
    """Native multi decision and final (cascade) decision; background index = n_signals."""
    class_native = class_final = None
    if probs is not None:
        class_native = np.argmax(probs, axis=1).astype(np.int16)   # includes the bkg output if present
        class_final = class_native.copy()
        if sb_scores is not None and apply_sb_cut:
            class_final = np.where(sb_scores >= threshold, class_native, n_signals).astype(np.int16)
    elif sb_scores is not None:
        # sb network only: "signal" regions cannot be split by channel -> 0 = signal-like, n_signals = background
        class_final = np.where(sb_scores >= threshold, 0, n_signals).astype(np.int16)
    return class_native, class_final


def make_record(*, kind, weights_raw, labels, sb_scores, probs, apply_sb_cut, threshold,
                luminosity_pb, phys_norm_events, sample_name, subset) -> dict:
    class_native, class_final = cascade(sb_scores, probs, labels.n_signals, apply_sb_cut, threshold)
    rec = {
        "kind_events": np.asarray(kind).astype(np.int32),
        "weights_raw": np.asarray(weights_raw, dtype=np.float64),
        "y_sb": labels.is_signal(kind).astype(np.int8),
        "y_class": labels.class_index(kind).astype(np.int16),
        "sb_scores": None if sb_scores is None else np.asarray(sb_scores, dtype=np.float32).ravel(),
        "probs": None if probs is None else np.asarray(probs, dtype=np.float32),
        "class_native": class_native,
        "class_final": class_final,
        "signal_names": list(labels.signal_names),
        "class_names": list(labels.class_names),
        "multi_has_bkg_output": bool(probs is not None and probs.shape[1] == labels.n_signals + 1),
        "sb_threshold": float(threshold),
        "apply_sb_cut": bool(apply_sb_cut and sb_scores is not None),
        "luminosity_pb": float(luminosity_pb),
        "phys_norm_events": int(phys_norm_events),
        "sample_name": str(sample_name),
        "subset": str(subset),
    }
    return rec


def record_yield_weights(rec: dict) -> np.ndarray:
    """Expected yield of every event of a record at its luminosity: w * L / N."""
    return physical_weights(rec["weights_raw"], rec["luminosity_pb"], rec["phys_norm_events"])


def save_record(rec: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {k: v for k, v in rec.items() if v is not None}
    for k in ("signal_names", "class_names"):
        data[k] = np.asarray(data[k], dtype="U")
    np.savez_compressed(path, **data)


def load_record(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        rec = {k: f[k] for k in f.files}
    for k in ARRAY_KEYS:
        rec.setdefault(k, None)
    for k in ("signal_names", "class_names"):
        rec[k] = [str(x) for x in rec[k]]
    for k in ("multi_has_bkg_output", "apply_sb_cut"):
        rec[k] = bool(rec[k])
    for k in ("sb_threshold", "luminosity_pb"):
        rec[k] = float(rec[k])
    rec["phys_norm_events"] = int(rec["phys_norm_events"])
    rec["sample_name"], rec["subset"] = str(rec["sample_name"]), str(rec["subset"])
    return rec


def merge_records(records: Sequence[dict]) -> dict:
    """Concatenate records of statistically independent samples of the same process (e.g. two halves).

    The physical yields of the merged record use N = sum of the N of the inputs.
    """
    ref = records[0]
    for r in records[1:]:
        for k in ("signal_names", "class_names", "multi_has_bkg_output", "apply_sb_cut"):
            if r[k] != ref[k]:
                raise ValueError(f"records differ in '{k}': {r[k]} vs {ref[k]}")
        if not np.isclose(r["sb_threshold"], ref["sb_threshold"]) or not np.isclose(r["luminosity_pb"], ref["luminosity_pb"]):
            raise ValueError("records differ in threshold or luminosity")
    out = dict(ref)
    for k in ARRAY_KEYS:
        if ref[k] is not None:
            out[k] = np.concatenate([r[k] for r in records], axis=0)
    out["phys_norm_events"] = sum(r["phys_norm_events"] for r in records)
    out["sample_name"] = "+".join(r["sample_name"] for r in records)
    out["subset"] = "+".join(dict.fromkeys(r["subset"] for r in records))
    return out


def recompute_cascade(rec: dict, threshold: float | None = None, apply_sb_cut: bool | None = None) -> dict:
    """Same record with a different sb threshold and/or cascade mode."""
    rec = dict(rec)
    if threshold is not None:
        rec["sb_threshold"] = float(threshold)
    if apply_sb_cut is not None:
        rec["apply_sb_cut"] = bool(apply_sb_cut and rec["sb_scores"] is not None)
    rec["class_native"], rec["class_final"] = cascade(rec["sb_scores"], rec["probs"], len(rec["signal_names"]),
                                                      rec["apply_sb_cut"], rec["sb_threshold"])
    return rec


def set_normalization(rec: dict, n_norm: int | None) -> dict:
    if n_norm:
        rec = dict(rec)
        rec["phys_norm_events"] = int(n_norm)
    return rec


# ----------------------------------------------------------------------------------------------
# export of the score distributions in tool-independent formats
# ----------------------------------------------------------------------------------------------
def score_columns(rec: dict) -> dict[str, np.ndarray]:
    cols = {}
    if rec["sb_scores"] is not None:
        cols["sb_score"] = rec["sb_scores"]
    if rec["probs"] is not None:
        out_names = rec["signal_names"] + ([rec["class_names"][-1]] if rec["multi_has_bkg_output"] else [])
        for j, name in enumerate(out_names):
            cols[f"prob_{name}"] = rec["probs"][:, j]
    return cols


def export_scores(rec: dict, out_dir: str | Path, bins: int = 50) -> None:
    """
    Write the final score distributions as

    * ``scores_events.csv.gz``  one row per event: labels, weights, every score, decisions;
    * ``score_histograms.csv``  binned distributions for every score and every true class:
      score, true_class, bin_low, bin_high, n_mc, yield, yield_err, yield_density
      (yield = sum of physical weights, yield_density = yield normalised to unit area).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w = record_yield_weights(rec)
    cols = score_columns(rec)
    names = rec["class_names"]

    table = pd.DataFrame({
        "kind_events": rec["kind_events"], "y_sb": rec["y_sb"], "y_class": rec["y_class"],
        "true_class_name": np.asarray(names)[rec["y_class"]],
        "weight_raw": rec["weights_raw"], "weight_phys": w, **cols,
        **{k: rec[k] for k in ("class_native", "class_final") if rec[k] is not None},
    })
    table.to_csv(out_dir / "scores_events.csv.gz", index=False, float_format="%.7g", compression="gzip")

    edges = np.linspace(0.0, 1.0, bins + 1)
    with open(out_dir / "score_histograms.csv", "w") as f:
        f.write("score,true_class,bin_low,bin_high,n_mc,yield,yield_err,yield_density\n")
        for score_name, s in cols.items():
            for c, cname in enumerate(names):
                m = rec["y_class"] == c
                if not m.any():
                    continue
                n_mc, _ = np.histogram(s[m], bins=edges)
                y, _ = np.histogram(s[m], bins=edges, weights=w[m])
                y2, _ = np.histogram(s[m], bins=edges, weights=w[m] ** 2)
                tot = y.sum()
                dens = y / (tot * np.diff(edges)) if tot > 0 else np.zeros_like(y)
                for b in range(bins):
                    f.write(f"{score_name},{cname},{edges[b]:.6g},{edges[b + 1]:.6g},{int(n_mc[b])},"
                            f"{y[b]:.8g},{np.sqrt(y2[b]):.8g},{dens[b]:.8g}\n")

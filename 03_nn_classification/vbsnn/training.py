"""Preparation of the training samples and training (or loading) of one network."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import keras
import numpy as np

from . import model as M
from .config import Labels, resolve_path
from .data import bootstrap_indices, fit_scaler, load_scaler, normalize_weights, physical_weights, save_scaler


@dataclass
class Network:
    kind: str                     # "sb" | "multi"
    model: keras.Model
    scaler: object
    feature_names: list[str]
    out_dir: Path
    n_outputs: int

    def scores(self, X_raw: np.ndarray) -> np.ndarray:
        from .inference import predict
        p = predict(self.model, self.scaler.transform(X_raw))
        return p.ravel() if self.kind == "sb" else p


# ----------------------------------------------------------------------------------------------
# weights
# ----------------------------------------------------------------------------------------------
def sb_training_weights(w_raw, kind, labels: Labels, net: dict) -> np.ndarray:
    wc = net["weights"]
    y = labels.is_signal(kind)
    if wc["class_weight"]["enabled"]:
        n, n_sig = len(y), y.sum()
        return np.where(y, n / (2.0 * n_sig) * wc["class_weight"]["signal_multiplier"], n / (2.0 * (n - n_sig)))
    w = np.asarray(w_raw, dtype=np.float64).copy()
    bal = wc["balance_signal_channels"]
    if bal["enabled"] and y.any():
        w[y] = normalize_weights(w[y], y=labels.class_index(kind)[y], mode=bal["mode"], alpha=bal["alpha"])
    norm = wc["normalization"]
    return normalize_weights(w, y=y.astype(int), mode=norm["mode"], alpha=norm["alpha"])


def multi_training_weights(w_raw, y_class, net: dict) -> np.ndarray:
    wc = net["weights"]
    norm = wc["normalization"]
    return normalize_weights(w_raw, y=y_class, mode=norm["mode"], alpha=norm["alpha"],
                             class_multipliers=wc["class_multipliers"])


def _unit_mean(w):
    return w / w.mean() if w.mean() > 0 else w


# ----------------------------------------------------------------------------------------------
# background selection for the multi network with a background output
# ----------------------------------------------------------------------------------------------
def select_background(is_signal, y_class, sb_scores, n_signals: int, easy_fraction: float,
                      sample_size: int | None, random_state: int) -> np.ndarray:
    """
    Positions to keep: all signal events plus a background sample made of

    * the (1 - easy_fraction) part with the highest sb score ("hard", signal-like background),
    * the easy_fraction part drawn at random from the rest of the sb spectrum, so that the
      background output also sees obvious background events.

    sample_size defaults to the size of the most populated signal class.
    """
    sig = np.flatnonzero(is_signal)
    bkg = np.flatnonzero(~is_signal)
    if sample_size is None:
        counts = np.bincount(y_class[sig], minlength=n_signals)[:n_signals]
        sample_size = int(counts.max()) if counts.size else 0
    if len(bkg) > sample_size:
        order = bkg[np.argsort(-sb_scores[bkg])]
        n_easy = int(round(sample_size * easy_fraction))
        hard, rest = order[:sample_size - n_easy], order[sample_size - n_easy:]
        rng = np.random.default_rng(random_state)
        easy = rng.choice(rest, size=min(n_easy, len(rest)), replace=False) if n_easy > 0 else np.array([], int)
        bkg = np.concatenate([hard, easy])
    print(f"[multi] background events kept: {len(bkg)} (easy fraction {easy_fraction})")
    return np.sort(np.concatenate([sig, bkg]))


# ----------------------------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------------------------
def _fit(kind, net, X_tr, y_tr, w_tr, X_va, y_va, w_va, y_va_int, w_va_phys, n_outputs, out_dir: Path,
         cm_threshold: float = 0.5):
    out_dir.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(net.get("seed", 42))
    model = M.build_model(kind, X_tr.shape[1], n_outputs, net)
    model.summary(print_fn=lambda s, **kw: print(s))
    steps = int(np.ceil(len(X_tr) / net["batch_size"]))
    M.compile_model(model, kind, net, steps)

    lr_logger = M.LearningRateLogger()
    cm_cb = None
    if net["confusion_matrix_every"]:
        cm_cb = M.ValidationConfusionMatrix(kind, X_va, y_va_int, w_va_phys, net["confusion_matrix_every"],
                                           cm_threshold)
    callbacks, monitor, mode = M.build_callbacks(kind, net, out_dir, lr_logger, cm_cb)

    t0 = time.time()
    history = model.fit(X_tr, y_tr, sample_weight=w_tr, validation_data=(X_va, y_va, w_va),
                        batch_size=net["batch_size"], epochs=net["epochs"], callbacks=callbacks, verbose=2)
    elapsed = time.time() - t0

    model.save(out_dir / "final_model.keras")          # weights of the best val_loss epoch (EarlyStopping)
    model.save_weights(out_dir / "final_model.weights.h5")
    M.save_history(history, out_dir / "history.csv")
    (out_dir / "history.json").write_text(json.dumps(
        {k: [float(v) for v in vals] for k, vals in history.history.items()}, indent=1))
    np.save(out_dir / "lr_per_batch.npy", np.asarray(lr_logger.batch_lr, dtype=np.float32))
    if cm_cb is not None:
        cm_cb.save(out_dir / "val_confusion_per_epoch.npz")

    hist = history.history
    best_epoch = None
    if monitor in hist:
        vals = np.asarray(hist[monitor])
        best_epoch = int(np.argmax(vals) if mode == "max" else np.argmin(vals)) + 1
    summary = {
        "epochs_run": len(hist.get("loss", [])), "seconds": round(elapsed, 1),
        "checkpoint_monitor": monitor, "checkpoint_mode": mode, "best_epoch_checkpoint": best_epoch,
        "best_epoch_val_loss": int(np.argmin(hist["val_loss"])) + 1 if "val_loss" in hist else None,
        "n_train": int(len(X_tr)), "n_val": int(len(X_va)), "n_features": int(X_tr.shape[1]),
        "train_class_counts": np.bincount(np.argmax(y_tr, 1) if y_tr.ndim == 2 and y_tr.shape[1] > 1
                                          else y_tr.ravel().astype(int)).tolist(),
        "train_weight_stats": {"min": float(w_tr.min()), "max": float(w_tr.max()),
                               "mean": float(w_tr.mean()), "std": float(w_tr.std())},
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=1))

    best = out_dir / "best_model.keras"
    use = net.get("use_for_inference", "best")
    if use == "best" and best.exists():
        model = keras.models.load_model(best, compile=False)
    return model


def save_inputs(out_dir: Path, raw_branches, feature_names, missing_reconstruction: bool, fill_values: dict,
                feature_engineering: dict) -> None:
    """Everything needed to rebuild the inputs of the network on another sample
    (together with scaler.pkl): branches read, missing-value treatment and fill values, feature names."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "features.json").write_text(json.dumps(
        {"raw_branches": list(raw_branches), "missing_reconstruction": bool(missing_reconstruction),
         "fill_values": fill_values, "feature_engineering": feature_engineering,
         "features": list(feature_names)}, indent=1))


def _save_common(out_dir: Path, net: dict, scaler, feature_names):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "network_config.json").write_text(json.dumps(net, indent=2))
    save_scaler(scaler, feature_names, out_dir)


def load_network(kind: str, cfg: dict, net: dict, feature_names, out_dir: Path) -> Network:
    """Load a previously trained network (.keras) and its scaler instead of training it."""
    model_path, scaler_path = resolve_path(cfg, net["model_path"]), resolve_path(cfg, net["scaler_path"])
    print(f"[{kind}] loading {model_path} (scaler {scaler_path})")
    model = keras.models.load_model(model_path, compile=False)
    scaler = load_scaler(scaler_path)
    n_in = model.input_shape[-1]
    if n_in != len(feature_names) or scaler.n_features_in_ != len(feature_names):
        raise ValueError(f"[{kind}] model expects {n_in} inputs, scaler {scaler.n_features_in_}, the input gives "
                         f"{len(feature_names)}: check exclude_branches and the feature_engineering options")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "loaded_from.json").write_text(json.dumps({"model": model_path, "scaler": scaler_path}, indent=1))
    return Network(kind, model, scaler, list(feature_names), out_dir, int(model.output_shape[-1]))


def train_sb(cfg, net, X_all, feature_names, kind, w_raw, split, labels: Labels, out_dir: Path) -> Network:
    """Train the signal/background network and save model, scaler, history and inputs."""
    tr, va = split["train"], split["val"]
    X_tr, k_tr, w_tr_raw = X_all[tr], kind[tr], w_raw[tr]
    if net["bootstrap"]:
        pos, factor = bootstrap_indices(k_tr, cfg["split"]["random_state"])
        X_tr, k_tr, w_tr_raw = X_tr[pos], k_tr[pos], w_tr_raw[pos] * factor
    scaler = fit_scaler(X_tr)
    _save_common(out_dir, net, scaler, feature_names)

    w_tr = sb_training_weights(w_tr_raw, k_tr, labels, net)
    if net["weights"]["validation"] == "raw":
        w_va = w_raw[va].astype(np.float64)
    else:
        w_va = sb_training_weights(w_raw[va], kind[va], labels, net)
    if net["weights"]["unit_mean"]:
        w_tr = _unit_mean(w_tr)
        if net["weights"]["validation"] != "raw":
            w_va = _unit_mean(w_va)

    y_tr = labels.is_signal(k_tr).astype(np.float32).reshape(-1, 1)
    y_va_int = labels.is_signal(kind[va]).astype(int)
    w_va_phys = physical_weights(w_raw[va], cfg["luminosity_pb"], len(va))
    model = _fit("sb", net, scaler.transform(X_tr), y_tr, w_tr, scaler.transform(X_all[va]),
                 y_va_int.astype(np.float32).reshape(-1, 1), w_va, y_va_int, w_va_phys, 1, out_dir,
                 cm_threshold=cfg["cascade"]["threshold"])
    return Network("sb", model, scaler, list(feature_names), out_dir, 1)


def train_multi(cfg, net, X_all, feature_names, kind, w_raw, split, labels: Labels,
                out_dir: Path, sb_scores_all: np.ndarray | None) -> Network:
    """Train the multiclass network (signal channels, optionally a background class)."""
    with_bkg = net["include_background_class"]
    n_out = labels.n_signals + (1 if with_bkg else 0)
    rs = cfg["split"]["random_state"]

    def subset(idx):
        is_sig, y = labels.is_signal(kind[idx]), labels.class_index(kind[idx])
        if not with_bkg:
            keep = np.flatnonzero(is_sig)                         # background has no multi label
        elif net["background_selection"]["enabled"]:
            sel = net["background_selection"]
            keep = select_background(is_sig, y, sb_scores_all[idx], labels.n_signals,
                                     sel["easy_fraction"], sel["sample_size"], rs)
        else:
            keep = np.arange(len(idx))
        return idx[keep]

    tr, va = subset(split["train"]), subset(split["val"])
    X_tr, y_tr_int, w_tr_raw = X_all[tr], labels.class_index(kind[tr]), w_raw[tr]
    if net["bootstrap"]:
        pos, factor = bootstrap_indices(y_tr_int, rs)
        X_tr, y_tr_int, w_tr_raw = X_tr[pos], y_tr_int[pos], w_tr_raw[pos] * factor
    scaler = fit_scaler(X_tr)
    _save_common(out_dir, net, scaler, feature_names)
    np.savez_compressed(out_dir / "multi_training_events.npz", train=tr, val=va)   # events used (before bootstrap)

    y_va_int = labels.class_index(kind[va])
    w_tr = multi_training_weights(w_tr_raw, y_tr_int, net)
    w_va = w_raw[va].astype(np.float64) if net["weights"]["validation"] == "raw" \
        else multi_training_weights(w_raw[va], y_va_int, net)
    if net["weights"]["unit_mean"]:
        w_tr = _unit_mean(w_tr)
        if net["weights"]["validation"] != "raw":
            w_va = _unit_mean(w_va)

    eye = np.eye(n_out, dtype=np.float32)
    w_va_phys = physical_weights(w_raw[va], cfg["luminosity_pb"], len(split["val"]))
    model = _fit("multi", net, scaler.transform(X_tr), eye[y_tr_int], w_tr, scaler.transform(X_all[va]),
                 eye[y_va_int], w_va, y_va_int, w_va_phys, n_out, out_dir)
    return Network("multi", model, scaler, list(feature_names), out_dir, n_out)

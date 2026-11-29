#!/usr/bin/env python3
"""
Train (or load) the sb and multi networks of one dataset and evaluate them.

Each network of the configuration is either trained (``"mode": "train"``) or
loaded from a previous run (``"mode": "load"`` with ``model_path`` and
``scaler_path``), so one network can be retrained while the other is kept
fixed. The multi network with a background output needs the sb network
(trained in the same run or loaded) to select the signal-like background.

Output (``output_dir`` of the configuration):

    config_used.json, split_indices.npz
    sb/, multi/              model (best_model.keras, final_model.keras), scaler.pkl/json,
                             features.json, network_config.json, history.csv/json,
                             history_live.csv, lr_per_batch.npy, val_confusion_per_epoch.npz,
                             training_summary.json, plots/
    evaluation/evaluation_{train,val,test}.npz      evaluation records (see vbsnn/inference.py)
    evaluation/features_test_{sb,multi}.npz         test-set input features
    evaluation/test/                                plots, tables, report, exported scores
    evaluation/overtraining/                        train vs test score distributions + KS test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vbsnn.config import Labels, load_config, resolve_path, save_config
from vbsnn.data import list_branches, load_root, load_split, make_split, save_split, select_branches
from vbsnn.features import build_feature_matrix
from vbsnn.inference import make_record, record_yield_weights, save_record
from vbsnn.metrics import univariate_ranking
from vbsnn.plotting import evaluate_record, plot_feature_ranking, plot_overtraining, plot_training
from vbsnn.training import load_network, save_inputs, train_multi, train_sb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="dataset configuration (JSON)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a configuration value, e.g. networks.sb.epochs=10 (repeatable)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    out = Path(resolve_path(cfg, cfg["output_dir"]))
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config_used.json")
    nets_cfg = cfg["networks"]
    if not nets_cfg:
        raise SystemExit("no network in the configuration")

    # ---- input --------------------------------------------------------------------------------
    # input variables: all the flat numeric branches, minus label, weight and excluded branches
    files = [resolve_path(cfg, f) for f in cfg["input_files"]]
    available = list_branches(files, cfg["tree_name"])
    base_exclude = [cfg["label_branch"], cfg["weight_branch"]] + list(cfg["exclude_branches"])
    raw_branches, saved_inputs = {}, {}
    for name, net in nets_cfg.items():
        prev = Path(resolve_path(cfg, net["model_path"])).parent / "features.json" if net["mode"] == "load" else None
        if prev is not None and prev.exists():        # loaded network: exactly its training inputs
            saved_inputs[name] = json.loads(prev.read_text())
            raw_branches[name] = saved_inputs[name]["raw_branches"]
        else:
            raw_branches[name] = select_branches(available, base_exclude + list(net["exclude_branches"]))
    needed = [b for br in raw_branches.values() for b in br] + [cfg["label_branch"], cfg["weight_branch"]]
    df = load_root(files, cfg["tree_name"], needed, cfg["chunk_size"], cfg["max_entries"])

    # classes (resolved from the input if "auto") and events kept
    labels = Labels.from_config(cfg, df[cfg["label_branch"]].to_numpy())
    keep = labels.keep_mask(df[cfg["label_branch"]].to_numpy(), cfg)
    if not keep.all():
        df = df.loc[keep].reset_index(drop=True)
        print(f"[data] {int((~keep).sum())} events removed, {len(df)} kept")
    labels.save(out / "labels.json")
    kind = df[cfg["label_branch"]].to_numpy().astype(int)
    w_raw = df[cfg["weight_branch"]].to_numpy(dtype=np.float64)
    n_events = len(kind)
    for c, name in enumerate(labels.class_names):
        print(f"[data] {name:>10s}: {int((labels.class_index(kind) == c).sum())} events")

    if cfg["split"]["indices_file"]:
        split = load_split(resolve_path(cfg, cfg["split"]["indices_file"]), n_events)
    else:
        sp = cfg["split"]
        split = make_split(kind, sp["test_size"], sp["val_size"], sp["random_state"])
    save_split(split, n_events, out / "split_indices.npz")

    X, names = {}, {}
    for name, net in nets_cfg.items():
        prev = saved_inputs.get(name, {})
        fe = prev.get("feature_engineering", cfg["feature_engineering"])
        X[name], names[name], missing, fill = build_feature_matrix(
            df, raw_branches[name], fe, prev.get("missing_reconstruction"), prev.get("fill_values") or None)
        save_inputs(out / name, raw_branches[name], names[name], missing, fill, fe)
        print(f"[{name}] {len(raw_branches[name])} branches -> {len(names[name])} input features")
    del df

    # ---- networks -----------------------------------------------------------------------------
    nets, sb_all, probs_all = {}, None, None
    if "sb" in nets_cfg:
        net = nets_cfg["sb"]
        nets["sb"] = (load_network("sb", cfg, net, names["sb"], out / "sb") if net["mode"] == "load" else
                      train_sb(cfg, net, X["sb"], names["sb"], kind, w_raw, split, labels, out / "sb"))
        sb_all = nets["sb"].scores(X["sb"])
    if "multi" in nets_cfg:
        net = nets_cfg["multi"]
        nets["multi"] = (load_network("multi", cfg, net, names["multi"], out / "multi") if net["mode"] == "load" else
                         train_multi(cfg, net, X["multi"], names["multi"], kind, w_raw, split,
                                     labels, out / "multi", sb_all))
        probs_all = nets["multi"].scores(X["multi"])
        if probs_all.shape[1] not in (labels.n_signals, labels.n_signals + 1):
            raise ValueError(f"multi network has {probs_all.shape[1]} outputs, expected {labels.n_signals} "
                             f"or {labels.n_signals + 1}")
    for name in nets:
        plot_training(out / name, labels.class_names)

    # ---- evaluation ---------------------------------------------------------------------------
    ev = cfg["evaluation"]
    ev_dir = out / "evaluation"
    records = {}
    for subset in ev["subsets"]:
        idx = split[subset]
        n_norm = len(idx) if cfg["physics_weight_normalization"] == "subset" else n_events
        records[subset] = make_record(
            kind=kind[idx], weights_raw=w_raw[idx], labels=labels,
            sb_scores=None if sb_all is None else sb_all[idx],
            probs=None if probs_all is None else probs_all[idx],
            apply_sb_cut=cfg["cascade"]["apply_sb_cut"], threshold=cfg["cascade"]["threshold"],
            luminosity_pb=cfg["luminosity_pb"], phys_norm_events=n_norm,
            sample_name=cfg["name"], subset=subset)
        save_record(records[subset], ev_dir / f"evaluation_{subset}.npz")

    if "test" in records:
        evaluate_record(records["test"], ev_dir / "test", ev["score_bins"], ev["threshold_scan_points"],
                        ev["report_thresholds"])
        if "train" in records:
            plot_overtraining(records["train"], records["test"], ev_dir / "overtraining")
        if ev["save_test_features"]:
            t = split["test"]
            rec = records["test"]
            for name in nets:
                np.savez_compressed(ev_dir / f"features_test_{name}.npz", X=X[name][t],
                                    feature_names=np.asarray(names[name], dtype="U"))
                rank = univariate_ranking(X[name][t], names[name], rec["y_sb"], rec["y_class"], record_yield_weights(rec),
                                          labels.signal_names)
                plot_feature_ranking(rank, ev_dir / "test" / f"feature_ranking_{name}.png")
    print(f"\nDone: {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
r"""
Apply trained networks to a new sample (any ROOT file with the same branches).

The networks are taken from a training run directory (``<run>/sb``, ``<run>/multi``:
model, scaler and feature list) or, for a network configured in ``load`` mode,
from its ``model_path``/``scaler_path``. The sample description (signals, label
and weight branches, luminosity, cascade threshold, feature engineering) comes
from the dataset configuration, which can be a different file from the one used
in training as long as the features are the same.

For every input file it writes

    <out>/evaluation_<sample>.npz      evaluation record (all scores, labels, weights)
    <out>/<sample>/                    plots, tables, report and exported score distributions
    <out>/<sample>_classified.root     (with --write-root) input branches + network outputs

and with several inputs also the merged record ``evaluation_merged.npz`` and its plots
(yields normalised with the total number of events).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import numpy as np
import uproot

from vbsnn.config import Labels, load_config, resolve_path
from vbsnn.data import list_branches, load_root, load_scaler, select_branches
from vbsnn.features import build_feature_matrix
from vbsnn.inference import make_record, merge_records, predict, save_record
from vbsnn.plotting import evaluate_record


def find_network(cfg: dict, run_dir: Path | None, name: str, model_file: str):
    """(model, scaler, inputs) of one network, or None if not available.

    inputs = {"raw_branches": [...], "missing_reconstruction": bool} as saved in training
    (None for a network given only through model_path/scaler_path: then the branches follow
    the exclude_branches of the configuration).
    """
    net = cfg["networks"].get(name)
    d = run_dir / name if run_dir is not None else None
    inputs = json.loads((d / "features.json").read_text()) if d and (d / "features.json").exists() else None
    if net is not None and net["mode"] == "load":
        return (keras.models.load_model(resolve_path(cfg, net["model_path"]), compile=False),
                load_scaler(resolve_path(cfg, net["scaler_path"])), inputs)
    if d is None or not d.is_dir():
        return None
    model_path = d / model_file if (d / model_file).exists() else d / "final_model.keras"
    if not model_path.exists():                       # network loaded in that run: follow the pointer
        src = json.loads((d / "loaded_from.json").read_text())
        model_path, scaler_path = Path(src["model"]), Path(src["scaler"])
    else:
        scaler_path = d / "scaler.pkl"
    print(f"[{name}] {model_path}")
    return keras.models.load_model(model_path, compile=False), load_scaler(scaler_path), inputs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="dataset configuration (JSON)")
    ap.add_argument("--run-dir", default=None, help="training run directory (default: output_dir of the config)")
    ap.add_argument("--inputs", nargs="+", default=None, help="ROOT files (default: input_files of the config)")
    ap.add_argument("--names", nargs="+", default=None, help="sample names (default: file stems)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--model-file", default="best_model.keras", help="model file inside <run>/<net>/")
    ap.add_argument("--threshold", type=float, default=None, help="override the cascade threshold")
    ap.add_argument("--write-root", action="store_true", help="write <sample>_classified.root")
    ap.add_argument("--no-plots", action="store_true", help="only write the records")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="configuration override")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    fe = cfg["feature_engineering"]
    run_dir = Path(args.run_dir) if args.run_dir else Path(resolve_path(cfg, cfg["output_dir"]))
    # the classes must be those the networks were trained with
    labels_file = run_dir / "labels.json"
    fixed_labels = Labels.load(labels_file) if labels_file.exists() and cfg["signals"] == "auto" else None
    nets = {n: find_network(cfg, run_dir, n, args.model_file) for n in ("sb", "multi")}
    nets = {n: v for n, v in nets.items() if v is not None}
    if not nets:
        raise SystemExit(f"no network found in {run_dir}")
    threshold = cfg["cascade"]["threshold"] if args.threshold is None else args.threshold

    inputs = args.inputs or [resolve_path(cfg, f) for f in cfg["input_files"]]
    names = args.names or [Path(f).stem for f in inputs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = cfg["evaluation"]
    records = []

    for path, sample in zip(inputs, names):
        branches, missing, fill, fe_net = {}, {}, {}, {}
        for n, (_, _, inputs) in nets.items():
            if inputs is not None:                      # exactly the inputs of the training
                branches[n], missing[n] = inputs["raw_branches"], inputs["missing_reconstruction"]
                fill[n] = inputs.get("fill_values") or None
                fe_net[n] = inputs.get("feature_engineering", fe)   # same transformations as in training
            else:
                exclude = [cfg["label_branch"], cfg["weight_branch"]] + list(cfg["exclude_branches"]) \
                    + list(cfg["networks"].get(n, {}).get("exclude_branches", []))
                branches[n], missing[n] = select_branches(list_branches([path], cfg["tree_name"]), exclude), None
                fill[n], fe_net[n] = None, fe
        needed = [b for br in branches.values() for b in br] + [cfg["label_branch"], cfg["weight_branch"]]
        df = load_root([path], cfg["tree_name"], needed, cfg["chunk_size"], cfg["max_entries"])
        labels = fixed_labels or Labels.from_config(cfg, df[cfg["label_branch"]].to_numpy())
        keep = labels.keep_mask(df[cfg["label_branch"]].to_numpy(), cfg)
        if not keep.all():
            df = df.loc[keep].reset_index(drop=True)
        kind = df[cfg["label_branch"]].to_numpy().astype(int)
        w_raw = df[cfg["weight_branch"]].to_numpy(dtype=np.float64)

        outputs = {}
        for n, (model, scaler, _) in nets.items():
            X, _, _, _ = build_feature_matrix(df, branches[n], fe_net[n], missing[n], fill[n])
            if X.shape[1] != scaler.n_features_in_ or X.shape[1] != model.input_shape[-1]:
                raise ValueError(f"[{n}] {X.shape[1]} features, scaler expects {scaler.n_features_in_}, "
                                 f"model {model.input_shape[-1]}")
            p = predict(model, scaler.transform(X))
            outputs[n] = p.ravel() if n == "sb" else p
        if "multi" in outputs and outputs["multi"].shape[1] not in (labels.n_signals, labels.n_signals + 1):
            raise ValueError(f"multi network has {outputs['multi'].shape[1]} outputs but {labels.n_signals} signal "
                             f"classes are defined: give the same 'signals' used in training")

        rec = make_record(kind=kind, weights_raw=w_raw, labels=labels, sb_scores=outputs.get("sb"),
                          probs=outputs.get("multi"), apply_sb_cut=cfg["cascade"]["apply_sb_cut"],
                          threshold=threshold, luminosity_pb=cfg["luminosity_pb"], phys_norm_events=len(kind),
                          sample_name=sample, subset="full")
        save_record(rec, out / f"evaluation_{sample}.npz")
        records.append(rec)
        if not args.no_plots:
            evaluate_record(rec, out / sample, ev["score_bins"], ev["threshold_scan_points"], ev["report_thresholds"])

        if args.write_root:
            table = {c: df[c].to_numpy() for c in df.columns if not c.startswith("_")}
            if rec["sb_scores"] is not None:
                table["SB_Score"] = rec["sb_scores"].astype(np.float64)
                table["SB_Selected"] = (rec["sb_scores"] >= threshold).astype(np.int32)
            if rec["probs"] is not None:
                out_names = labels.signal_names + ([labels.background_name] if rec["multi_has_bkg_output"] else [])
                for j, nm in enumerate(out_names):
                    table[f"prob_{nm}"] = rec["probs"][:, j].astype(np.float64)
                table["class_native"] = rec["class_native"].astype(np.int32)
            if rec["class_final"] is not None:
                table["class_predicted"] = rec["class_final"].astype(np.int32)
            # ROOT branch names cannot contain spaces
            table = {k.replace(" ", "_"): np.asarray(v) for k, v in table.items()}
            with uproot.recreate(out / f"{sample}_classified.root") as f:
                f.mktree(cfg["tree_name"], {k: v.dtype for k, v in table.items()})   # TTree
                f[cfg["tree_name"]].extend(table)
            print(f"[root] {out / f'{sample}_classified.root'}")

    if len(records) > 1:
        merged = merge_records(records)
        save_record(merged, out / "evaluation_merged.npz")
        if not args.no_plots:
            evaluate_record(merged, out / "merged", ev["score_bins"], ev["threshold_scan_points"], ev["report_thresholds"])
    print(f"\nDone: {out}")


if __name__ == "__main__":
    main()

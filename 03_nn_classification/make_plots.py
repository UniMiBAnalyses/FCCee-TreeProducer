#!/usr/bin/env python3
r"""
Redo every plot from the saved files, without the networks.

* evaluation records (one or more ``evaluation_*.npz``; several records of
  independent samples, e.g. the two halves of a dataset, are merged);
* optionally a different cascade threshold / cascade mode or yield normalisation;
* optionally the training record for the overtraining check;
* optionally the training directories (history, learning rate, per-epoch matrices);
* optionally the saved test features for the univariate feature ranking.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from vbsnn.inference import load_record, merge_records, record_yield_weights, recompute_cascade, set_normalization
from vbsnn.metrics import univariate_ranking
from vbsnn.plotting import evaluate_record, plot_feature_ranking, plot_overtraining, plot_training


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", nargs="+", required=True, help="evaluation record(s) (.npz), merged if several")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--threshold", type=float, default=None, help="recompute the cascade with this sb threshold")
    ap.add_argument("--cascade", choices=["on", "off"], default=None, help="force the sb cut on/off")
    ap.add_argument("--norm-events", type=int, default=None,
                    help="N used for the physical yields w*L/N (default: the one stored in the record)")
    ap.add_argument("--train-record", default=None, help="training-set record for the overtraining plots")
    ap.add_argument("--training-dirs", nargs="*", default=[], help="network directories of a training run")
    ap.add_argument("--features", nargs="*", default=[], help="features_test_*.npz for the feature ranking")
    ap.add_argument("--bins", type=int, default=50)
    ap.add_argument("--scan-points", type=int, default=300)
    ap.add_argument("--report-thresholds", type=float, nargs="*", default=[0.5, 0.85, 0.95])
    ap.add_argument("--no-export", action="store_true", help="do not rewrite the exported score tables")
    args = ap.parse_args()

    records = [load_record(p) for p in args.records]
    rec = merge_records(records) if len(records) > 1 else records[0]
    rec = set_normalization(rec, args.norm_events)
    if args.threshold is not None or args.cascade is not None:
        rec = recompute_cascade(rec, args.threshold, None if args.cascade is None else args.cascade == "on")
    out = Path(args.out)
    evaluate_record(rec, out, args.bins, args.scan_points, args.report_thresholds, export=not args.no_export)

    if args.train_record:
        plot_overtraining(load_record(args.train_record), rec, out / "overtraining")
    for d in args.training_dirs:
        plot_training(Path(d), rec["class_names"])
    for f in args.features:
        with np.load(f) as z:
            X, names = z["X"], [str(n) for n in z["feature_names"]]
        if len(X) != len(rec["y_sb"]):
            raise SystemExit(f"{f}: {len(X)} events, record has {len(rec['y_sb'])} (use the matching test record)")
        rank = univariate_ranking(X, names, rec["y_sb"], rec["y_class"], record_yield_weights(rec), rec["signal_names"])
        plot_feature_ranking(rank, out / f"feature_ranking_{Path(f).stem.replace('features_test_', '')}.png")


if __name__ == "__main__":
    main()

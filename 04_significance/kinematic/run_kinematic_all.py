#!/usr/bin/env python3
"""
run_kinematic_all.py
====================
Runs kinematic_datacards.py (mode "rank") on every dataset (2l, 4l, 6l, ...) of run_kinematic_all_config.json.
For every dataset and for EVERY signal label, kinematic_datacards.py studies ALL the kinematic variables
(single-variable shape significance + best cut window, validated on independent events), writes the
datacards of the best variables and runs the greedy cut flow. This script then organises the results
and collects them in summary CSV files.

Usage:
    python run_kinematic_all.py [--config run_kinematic_all_config.json] [--datasets 2l 4l 6l] [--outdir results]
                      [--overwrite] [--no-cutflow] [--tee] [--kinematic-datacards path/to/kinematic_datacards.py]

Output layout (everything needed to know HOW a datacard was made is in its path and in its info.json):

    results/
      RUN_INFO.json                      parameters of the whole run
      summary_best_variable.csv          best variables for every (dataset, signal)
      summary_cutflow.csv                best cut selection for every (dataset, signal)
      <dataset>/                         e.g. 2l
        config_used.json                 exact config given to kinematic_datacards.py
        run.log                          full log of the run (also the no-cut baselines)
        rank_variables.csv               ALL the variables, for every signal, ranked
        cutflow.json                     cut flow details
        <signal>/                        e.g. WW
          shape__<variable>/             datacards of the SHAPE analysis of one variable
            datacard_*.txt  [shapes.root]  yields.csv  run_combine.sh  info.json
          cutflow__cut_and_count/        datacard of the cut-and-count with the cut flow selection
            datacard_combined.txt  yields.csv  run_combine.sh  info.json
"""
import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def sanitize(name):
    return re.sub(r"\W", "_", name)


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in fields})


def fmt(x, nd=3):
    return "nan" if (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


# ----------------------------------------------------------------------------
# config of kinematic_datacards.py for one dataset
# ----------------------------------------------------------------------------
def check_dataset(name, ds):
    """returns a list of problems (empty if the dataset can be run)"""
    problems = []
    if not ds.get("samples"):
        problems.append("no 'samples'")
    for s in ds.get("samples", []):
        if not s.get("file"):
            problems.append("sample without 'file'")
        elif not Path(s["file"]).exists():
            problems.append(f"file not found: {s['file']}")
        if not isinstance(s.get("total_events"), (int, float)) or s.get("total_events", 0) <= 0:
            problems.append(f"'total_events' missing or not a positive number for {s.get('file')}")
    if not ds.get("signals"):
        problems.append("no 'signals'")
    return problems


def build_config(g, ds_name, ds, ds_dir, use_cutflow):
    """kinematic_datacards.py configuration of one dataset from the global configuration."""
    processes = {}
    for sig, codes in ds["signals"].items():
        processes[sig] = {"codes": codes if isinstance(codes, list) else [codes], "signal": True}
    for bkg, codes in ds.get("background", {"BKG": [1, 2]}).items():
        processes[bkg] = {"codes": codes if isinstance(codes, list) else [codes], "signal": False}
    # optional multiplicative factors on the yields (e.g. BR_target / BR_generated):
    #   scale_all     -> every process;   scale_signals -> only the signal processes;
    #   scale         -> {process: factor}, overrides the two above
    if ds.get("scale_all") is not None:
        for v in processes.values():
            v["scale"] = float(ds["scale_all"])
    elif ds.get("scale_signals") is not None:
        for v in processes.values():
            if v["signal"]:
                v["scale"] = float(ds["scale_signals"])
    for pname, factor in ds.get("scale", {}).items():
        if pname not in processes:
            sys.exit(f"ERROR: dataset {ds_name}: 'scale' refers to an unknown process '{pname}' ({list(processes)})")
        processes[pname]["scale"] = float(factor)
    systs = list(g.get("systematics_common", []))
    if ds.get("xs"):
        systs.append({"name": "xs", "value": ds["xs"]})
    rank = dict(g["rank"])
    rank.update(ds.get("rank", {}))            # optional per-dataset override (e.g. a restricted list of variables)
    rank["per_signal"] = True
    cfg = {
        "lumi_pb": g["lumi_pb"], "tree": g.get("tree", "Events"),
        "kind_branch": g.get("kind_branch", "kind_events"), "weight_branch": g.get("weight_branch", "Weight_weight"),
        "samples": ds["samples"], "processes": processes,
        "mode": "rank", "format": g.get("format", "counting"),
        "rank": rank, "systematics": systs,
        "mc_stat": bool(g.get("mc_stat", False)), "min_raw_warn": int(g.get("min_raw_warn", 10)),
        "outdir": str(ds_dir),
    }
    if ds.get("preselection"):
        cfg["preselection"] = ds["preselection"]
    cf = dict(g.get("cutflow", {}))
    if use_cutflow and cf.get("enabled", True):
        cf.pop("enabled", None)
        cfg["cutflow"] = cf
    return cfg


# ----------------------------------------------------------------------------
# run + post-processing
# ----------------------------------------------------------------------------
def run_dataset(make_py, cfg_path, ds_dir, tee):
    log = ds_dir / "run.log"
    cmd = [sys.executable, str(make_py), str(cfg_path), "--mode", "rank", "--outdir", str(ds_dir)]
    with open(log, "w") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            lf.write(line)
            if tee:
                print("    " + line, end="")
        rc = p.wait()
    if rc != 0:
        tail = log.read_text().strip().splitlines()[-12:]
        print("    FAILED (return code %d). Last lines of %s:\n      %s" % (rc, log, "\n      ".join(tail)))
    return rc == 0


BASELINE_RE = re.compile(r"=== signal = (\S+)\s+\(background = all the other labels\) \| no-cut baseline: "
                         r"S = (\S+), B = (\S+), Z_Asimov = (\S+) ===")


def parse_baselines(log_path):
    out = {}
    for m in BASELINE_RE.finditer(Path(log_path).read_text()):
        out[m.group(1)] = (to_float(m.group(2)), to_float(m.group(3)), to_float(m.group(4)))
    return out


def organise(g, ds_name, ds, cfg, ds_dir, rank_rows, cutflow):
    """rename the card folders with the method in the name and write an info.json in each of them"""
    by_sig_var = {(r["signal"], sanitize(r["variable"])): r for r in rank_rows}
    base_info = {
        "dataset": ds_name, "samples": ds["samples"], "lumi_pb": cfg["lumi_pb"],
        "systematics": cfg["systematics"], "mc_stat_nuisances": cfg["mc_stat"],
        "preselection": cfg.get("preselection", ""), "card_format": cfg["format"],
        "all_labels": {k: v["codes"] for k, v in cfg["processes"].items()},
        "yield_scale_factors": {k: v.get("scale", 1.0) for k, v in cfg["processes"].items()},
        "derived_from_dataset": ds.get("_like"),
        "config_used": "../../config_used.json (rank + cutflow settings inside)",
        "generated_with": "kinematic_datacards.py --mode rank (run_kinematic_all.py)",
    }
    for sig in ds["signals"]:
        sig_dir = ds_dir / sanitize(sig)
        if not sig_dir.is_dir():
            continue
        others = [k for k in cfg["processes"] if k != sig]
        for sub in sorted(p for p in sig_dir.iterdir() if p.is_dir()):
            if sub.name.startswith(("shape__", "cutflow__")):
                continue
            if sub.name == "cutflow":
                new, method = sig_dir / "cutflow__cut_and_count", "cut_and_count"
            else:
                new, method = sig_dir / f"shape__{sub.name}", "shape"
            sub.rename(new)
            info = dict(base_info, signal=sig, signal_label_codes=cfg["processes"][sig]["codes"],
                        background_labels=others, method=method)
            if method == "shape":
                r = by_sig_var.get((sig, sub.name), {})
                info.update({
                    "description": "single-variable shape analysis: one channel per merged bin of the variable",
                    "variable": r.get("variable", sub.name),
                    "binning": f"{cfg['rank'].get('nbins', 40)} equal-width bins between range_lo and range_hi "
                               f"(quantiles of the data, extended to the signal), tails folded into the first/last bin, "
                               f"bins merged until each has >= {cfg['rank'].get('min_bkg_raw', 20)} raw background MC events",
                    "range_lo": to_float(r.get("range_lo")), "range_hi": to_float(r.get("range_hi")),
                    "bins_after_merge": r.get("bins_after_merge"),
                    "z_shape_asimov": to_float(r.get("z_shape")),
                    "best_single_window": r.get("window"), "z_cut_optimisation": to_float(r.get("z_cut_opt")),
                    "z_cut_validation_odd_events": to_float(r.get("z_cut_odd")),
                    "rank_in_dataset_for_this_signal": r.get("rank"),
                })
            else:
                c = (cutflow or {}).get(sig, {})
                info.update({
                    "description": "cut-and-count on the selection found by the greedy+refined cut flow",
                    "selection": c.get("expression", ""), "steps": c.get("steps", []),
                    "z_final": c.get("z_final"), "z_no_cuts": c.get("z_nocut"),
                    "cutflow_settings": cfg.get("cutflow", {}),
                    "note": "z_final.test = Z on events never used in any decision: the number to quote",
                })
            (new / "info.json").write_text(json.dumps(info, indent=2, default=str))


def collect(ds_name, ds, ds_dir, top_n, ratio):
    """returns (best-variable rows, cutflow rows) of one dataset"""
    best_rows, cut_rows = [], []
    rank_rows = read_csv(ds_dir / "rank_variables.csv") if (ds_dir / "rank_variables.csv").exists() else []
    baselines = parse_baselines(ds_dir / "run.log")
    cutflow = {}
    if (ds_dir / "cutflow.json").exists():
        cutflow = json.loads((ds_dir / "cutflow.json").read_text())
    for sig in ds["signals"]:
        S0, B0, Z0 = baselines.get(sig, (math.nan,) * 3)
        rows = [r for r in rank_rows if r["signal"] == sig]
        for r in rows[:top_n]:
            zs, zo = to_float(r["z_shape"]), to_float(r["z_cut_odd"])
            cons = zo / zs if zs and not math.isnan(zs) and not math.isnan(zo) else math.nan
            best_rows.append({
                "dataset": ds_name, "signal": sig, "rank": r["rank"], "variable": r["variable"],
                "z_shape": zs, "baseline_z_no_cuts": Z0, "gain_over_baseline": zs / Z0 if Z0 else math.nan,
                "bins_after_merge": r["bins_after_merge"], "best_window": r["window"],
                "z_cut_opt": to_float(r["z_cut_opt"]), "z_cut_odd": zo, "consistency_cut_odd_over_shape": cons,
                "check": ("ok" if (not math.isnan(cons) and cons >= ratio) else
                          "Z_cut_odd << Z_shape: possible MC fluctuation in the tails"),
                "signal_yield_no_cuts": S0, "background_yield_no_cuts": B0,
                "card_folder": f"{ds_name}/{sanitize(sig)}/shape__{sanitize(r['variable'])}",
            })
        c = cutflow.get(sig)
        if c is not None:
            zf, z0 = c.get("z_final") or {}, c.get("z_nocut") or {}
            cut_rows.append({
                "dataset": ds_name, "signal": sig, "n_cuts": len(c.get("steps", [])),
                "selection": c.get("expression", ""),
                "z_no_cuts_test": z0.get("test", math.nan),
                "z_final_opt": zf.get("opt", math.nan), "z_final_val": zf.get("val", math.nan),
                "z_final_test": zf.get("test", math.nan),
                "best_variable_z_shape": to_float(rows[0]["z_shape"]) if rows else math.nan,
                "card_folder": f"{ds_name}/{sanitize(sig)}/cutflow__cut_and_count" if c.get("expression") else "",
            })
    return rank_rows, cutflow, best_rows, cut_rows


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="run_kinematic_all_config.json")
    ap.add_argument("--datasets", nargs="+", help="subset of the datasets of the config (default: all)")
    ap.add_argument("--outdir", help="results directory (default: 'outdir' of the config)")
    ap.add_argument("--overwrite", action="store_true", help="delete and recreate the folder of a dataset that already exists")
    ap.add_argument("--no-cutflow", action="store_true", help="skip the greedy cut flow")
    ap.add_argument("--tee", action="store_true", help="also print the log of kinematic_datacards.py on screen")
    ap.add_argument("--kinematic-datacards", default=None, help="path of kinematic_datacards.py (default: next to this script)")
    args = ap.parse_args()

    g = json.load(open(args.config))
    make_py = Path(args.kinematic_datacards) if args.kinematic_datacards else Path(__file__).resolve().parent / "kinematic_datacards.py"
    if not make_py.exists():
        sys.exit(f"ERROR: {make_py} not found (use --kinematic-datacards)")
    out = Path(args.outdir or g.get("outdir", "results"))
    names = args.datasets or [n for n in g["datasets"] if not n.startswith("_")]   # keys starting with _ are comments
    unknown = [n for n in names if n not in g["datasets"]]
    if unknown:
        sys.exit(f"ERROR: unknown datasets {unknown} (available: {[n for n in g['datasets'] if not n.startswith('_')]})")
    out.mkdir(parents=True, exist_ok=True)

    # a dataset with "like": "<other>" inherits the definition of <other> (files, total_events, signals, ...)
    # and overrides only the keys written in it (e.g. scale_signals)
    for n in [n for n in g["datasets"] if not n.startswith("_")]:
        d = g["datasets"][n]
        if "like" in d:
            if d["like"] not in g["datasets"] or "like" in g["datasets"][d["like"]]:
                sys.exit(f"ERROR: dataset {n}: 'like' must name another dataset defined without 'like'")
            base = g["datasets"][d["like"]]
            g["datasets"][n] = {**base, **{k: v for k, v in d.items() if k != "like"}, "_like": d["like"]}

    all_best, all_cut, done = [], [], []
    for name in names:
        ds = g["datasets"][name]
        print(f"\n=== dataset {name} ===")
        problems = check_dataset(name, ds)
        if problems:
            print("  SKIPPED: " + "; ".join(problems))
            continue
        ds_dir = out / name
        if ds_dir.exists() and any(ds_dir.iterdir()):
            if not args.overwrite:
                print(f"  SKIPPED: {ds_dir} already exists (use --overwrite to recreate it, or another --outdir)")
                continue
            shutil.rmtree(ds_dir)
        ds_dir.mkdir(parents=True)
        cfg = build_config(g, name, ds, ds_dir, use_cutflow=not args.no_cutflow)
        cfg_path = ds_dir / "config_used.json"
        cfg_path.write_text(json.dumps(cfg, indent=2))
        print(f"  signals: {list(ds['signals'])} | files: {[s['file'] for s in ds['samples']]}")
        print(f"  running kinematic_datacards.py (all variables, every signal) ... log: {ds_dir / 'run.log'}")
        if not run_dataset(make_py, cfg_path, ds_dir, args.tee):
            continue
        rank_rows, cutflow, best_rows, cut_rows = collect(name, ds, ds_dir, int(g.get("summary_top_n", 3)),
                                                          float(g.get("robust_ratio", 0.7)))
        organise(g, name, ds, cfg, ds_dir, rank_rows, cutflow)
        all_best += best_rows
        all_cut += cut_rows
        done.append(name)
        print(f"  done: {len(rank_rows)} (signal, variable) rows in {ds_dir / 'rank_variables.csv'}")

    # ---- global summaries (when only some datasets are re-run, previous rows of the others are kept)
    best_path, cut_path = out / "summary_best_variable.csv", out / "summary_cutflow.csv"
    best_fields = ["dataset", "signal", "rank", "variable", "z_shape", "baseline_z_no_cuts", "gain_over_baseline",
                   "bins_after_merge", "best_window", "z_cut_opt", "z_cut_odd", "consistency_cut_odd_over_shape",
                   "check", "signal_yield_no_cuts", "background_yield_no_cuts", "card_folder"]
    cut_fields = ["dataset", "signal", "n_cuts", "selection", "z_no_cuts_test", "z_final_opt", "z_final_val",
                  "z_final_test", "best_variable_z_shape", "card_folder"]
    for path, new, fields in ((best_path, all_best, best_fields), (cut_path, all_cut, cut_fields)):
        old = [r for r in (read_csv(path) if path.exists() else []) if r["dataset"] not in done]
        write_csv(path, old + new, fields)
    (out / "RUN_INFO.json").write_text(json.dumps({"datasets_run": done, "args": vars(args), "global_config": g}, indent=2, default=str))

    # ---- screen summary
    if all_best:
        print("\n=== SUMMARY: best variable per (dataset, signal) ===")
        print(f"{'dataset':<8}{'signal':<8}{'best variable':<22}{'Z_shape':>9}{'baseline':>10}{'x':>7}{'Z_cut_odd':>11}  check")
        for r in all_best:
            if str(r["rank"]) == "1":
                print(f"{r['dataset']:<8}{r['signal']:<8}{r['variable']:<22}{fmt(r['z_shape']):>9}"
                      f"{fmt(r['baseline_z_no_cuts']):>10}{fmt(r['gain_over_baseline'], 1):>7}{fmt(r['z_cut_odd']):>11}  {r['check']}")
    if all_cut:
        print("\n=== SUMMARY: cut flow (Z_test = events never used in any decision) ===")
        print(f"{'dataset':<8}{'signal':<8}{'cuts':>5}{'Z_no_cuts':>11}{'Z_test':>9}  selection")
        for r in all_cut:
            print(f"{r['dataset']:<8}{r['signal']:<8}{r['n_cuts']:>5}{fmt(r['z_no_cuts_test']):>11}"
                  f"{fmt(r['z_final_test']):>9}  {r['selection'] or '(no cut passed the validation)'}")
    print(f"\nResults in {out}/  (summary_best_variable.csv, summary_cutflow.csv, one folder per dataset)")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Expected significance versus integrated luminosity from the NN signal regions.

Input: one-signal-at-a-time datacards (output of make_single_signal_cards.py)

    <cards>/<dataset>/<signal>/datacard_<region>.txt

For every dataset and signal the NN regions are combined into one likelihood
(lumi and EW nuisances shared); for every signal present in several datasets the
regions of all datasets are also combined (same-name nuisances are correlated).
Every scan can be repeated for several yield re-weightings (see
significance_config.json: fully leptonic, semileptonic and fully hadronic
extrapolations, signal-only rescaling, ...).

Output (in --out):

    <reweighting>/<dataset>/significance_<signal>.png       one dataset
    <reweighting>/combined/significance_<signal>.png        datasets combined (+ each dataset dotted)
    <reweighting>/summary/significance_<signal>.png         Combine curves of each dataset and of the combination
    summary.csv                                             all the values at the nominal luminosity
    curves.csv                                              all the curves, point by point
    _cache/                                                 merged cards and cached Combine results
"""
from __future__ import annotations

import argparse
from pathlib import Path

from significance_lib import Engine, merge_cards, per_bin_s_b
from significance_plots import Scanner, curve_rows, load_settings, plot_overlay, plot_standard, summary_row, write_csv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cards", required=True, help="directory <dataset>/<signal>/datacard_<region>.txt")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--config", default=None, help="settings (default: significance_config.json)")
    ap.add_argument("--datasets", nargs="+", default=None, help="datasets (default: all sub-directories)")
    ap.add_argument("--signals", nargs="+", default=None, help="signals (default: all)")
    ap.add_argument("--reweightings", nargs="+", default=["fl"], help="re-weightings of the config (default: fl)")
    ap.add_argument("--parts", nargs="+", choices=["single", "combined", "summary"],
                    default=["single", "combined", "summary"])
    ap.add_argument("--jobs", type=int, default=4, help="Combine points run in parallel")
    ap.add_argument("--no-stat-curve", action="store_true", help="skip the curve without nuisances")
    ap.add_argument("--no-fallback", action="store_true", help="omit points where Combine fails (no Python replica)")
    ap.add_argument("--replica-only", action="store_true", help="do not use Combine, only the Python replica")
    ap.add_argument("--summary-linear", action="store_true", help="linear y axis in the summary plots")
    args = ap.parse_args()

    settings = load_settings(args.config)
    out, cards = Path(args.out), Path(args.cards)
    engine = Engine(out / "_cache" / "points.json", use_combine=not args.replica_only, fallback=not args.no_fallback)
    scanner = Scanner(settings, engine, args.jobs, not args.no_stat_curve)
    work = out / "_cache" / "cards"
    ds_info = settings["datasets"]

    avail = {}
    for d in sorted(p for p in cards.iterdir() if p.is_dir() and not p.name.startswith("_")):
        if args.datasets and d.name not in args.datasets:
            continue
        sigs = sorted(s.name for s in d.iterdir() if s.is_dir() and any(s.glob("datacard_*.txt")))
        if args.signals:
            sigs = [s for s in sigs if s in args.signals]
        if sigs:
            avail[d.name] = sigs
    if not avail:
        raise SystemExit(f"no datacards found in {cards}")
    print("datasets and signals:", avail)

    def regions(ds, sig):
        files = sorted((cards / ds / sig).glob("datacard_*.txt"))
        return [(f.stem.replace("datacard_", ""), str(f)) for f in files]

    summary, curves = [], []
    for rw_name in args.reweightings:
        rw = settings["reweightings"][rw_name]
        suffix = f" ({rw['title']})" if rw.get("title") else ""
        single = {}
        for ds, sigs in avail.items():
            label = ds_info.get(ds, {}).get("label", ds)
            for sig in sigs:
                pairs = regions(ds, sig)
                card = merge_cards(pairs, work / ds / sig / "combined.txt", engine.use_combine)
                print(f"[{rw_name}] {ds} {sig}: regions {[p for p, _ in pairs]}", flush=True)
                r = scanner.analyse(card, rw)
                single[(ds, sig)] = r
                if "single" in args.parts:
                    plot_standard(out / rw_name / ds / f"significance_{sig}.png",
                                  f"{sig.replace('_', '+')} signal, {label}{suffix}", r, settings)
                summary.append(summary_row(r, reweighting=rw_name, dataset=ds, signal=sig))
                curves += curve_rows(settings, r, reweighting=rw_name, dataset=ds, signal=sig)
                print(f"   Z({settings['luminosity_nominal_ab']} ab^-1): Combine {r['zc'][0]:.4g} [{r['zc'][1]}], "
                      f"Asimov {r['z_asimov']:.4g}, S/sqrtB {r['z_s_sqrt_b']:.4g}")

        if not {"combined", "summary"} & set(args.parts):
            continue
        for sig in sorted({s for v in avail.values() for s in v}):
            dss = [ds for ds in avail if sig in avail[ds]]
            if len(dss) < 2:
                continue
            pairs, channels = [], []
            for ds in dss:
                for reg, path in regions(ds, sig):
                    pairs.append((f"d{ds}_{reg}", path))          # channel names must not start with a digit
                    channels += list(per_bin_s_b(path).values())
            card = merge_cards(pairs, work / "combined" / sig / "combined_all.txt", engine.use_combine)
            print(f"[{rw_name}] combined {sig}: datasets {dss}", flush=True)
            r = scanner.analyse(card, rw, channels)
            parts = {ds: single[(ds, sig)]["comb"] for ds in dss}
            colors = {ds: ds_info.get(ds, {}).get("color") for ds in dss}
            if "combined" in args.parts:
                plot_standard(out / rw_name / "combined" / f"significance_{sig}.png",
                              f"{sig.replace('_', '+')} signal, {'+'.join(dss)} combined{suffix}", r, settings,
                              parts, colors)
            if "summary" in args.parts:
                named = {ds_info.get(ds, {}).get("short", ds): single[(ds, sig)]["comb"] for ds in dss}
                named_colors = {ds_info.get(ds, {}).get("short", ds): colors[ds] for ds in dss}
                plot_overlay(out / rw_name / "summary" / f"significance_{sig}.png",
                             f"{sig.replace('_', '+')} signal: NN-based significance{suffix}", named, settings,
                             r["comb"], named_colors, log=not args.summary_linear)
            summary.append(summary_row(r, reweighting=rw_name, dataset="+".join(dss), signal=sig,
                                       **{f"Z_combine_{ds}": single[(ds, sig)]["zc"][0] for ds in dss}))
            curves += curve_rows(settings, r, reweighting=rw_name, dataset="+".join(dss), signal=sig)

    write_csv(out / "summary.csv", summary)
    write_csv(out / "curves.csv", curves)
    scanner.close()
    n_rep = sum(r["replica_points"] for r in summary)
    print(f"\nDone: {out / 'summary.csv'}" + (f"  ({n_rep} curve points from the Python replica, no marker)" if n_rep else ""))


if __name__ == "__main__":
    main()

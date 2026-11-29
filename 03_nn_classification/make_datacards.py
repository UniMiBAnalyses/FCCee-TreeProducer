#!/usr/bin/env python3
r"""
Counting-experiment datacards (Combine) for the NN signal regions.

Every signal class of the cascade defines one region (events with
``class_final == class``). In each region the rate of every generator-level
process is its expected yield, sum(w * L / N), at the luminosity of the record
(optionally rescaled with ``--lumi`` and ``--scale``). The region's own
process gets id 0, the other VBS processes negative ids (all are "signal" for
Combine, i.e. any-VBS hypothesis), the background id 1; the observation is
the Asimov value (sum of all rates). One-signal-at-a-time cards are made from
these by ``04_significance/make_single_signal_cards.py``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vbsnn.config import load_config
from vbsnn.inference import load_record, merge_records, record_yield_weights, recompute_cascade, set_normalization


def write_card(path: Path, region: str, procs: list[str], ids: dict, rates: dict, systematics: list[tuple],
               auto_mc_stats: bool, header: str) -> None:
    w = 14
    lines = [f"# {header}", "imax 1", f"jmax {len(procs) - 1}", "kmax *", "-" * 90,
             f"bin          {region}", f"observation  {sum(rates.values()):.8g}", "-" * 90,
             "bin          " + "".join(f"{region:>{w}s}" for _ in procs),
             "process      " + "".join(f"{p:>{w}s}" for p in procs),
             "process      " + "".join(f"{ids[p]:>{w}d}" for p in procs),
             "rate         " + "".join(f"{rates[p]:>{w}.6g}" for p in procs), "-" * 90]
    for name, typ, value in systematics:
        lines.append(f"{name:<7s}{typ:<6s}" + "".join(f"{value:>{w}s}" for _ in procs))
    if auto_mc_stats:
        lines.append(f"{region} autoMCStats 0 0 1")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", nargs="+", required=True, help="evaluation record(s), merged if several")
    ap.add_argument("--config", default=None, help="dataset configuration (datacards section)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--threshold", type=float, default=None, help="recompute the cascade with this sb threshold")
    ap.add_argument("--norm-events", type=int, default=None, help="N of the physical yields (default: stored)")
    ap.add_argument("--lumi", type=float, default=None, help="target luminosity [ab^-1] (default: the record's)")
    ap.add_argument("--scale", type=float, default=1.0, help="extra factor on every yield (e.g. BR reweighting)")
    ap.add_argument("--scale-signal", type=float, default=1.0, help="extra factor on the VBS yields only")
    ap.add_argument("--scale-background", type=float, default=1.0, help="extra factor on the background only")
    ap.add_argument("--lumi-lnN", type=float, default=None, help="luminosity uncertainty (default: config or 1.001)")
    ap.add_argument("--ew-lnN", type=float, nargs=2, default=None, metavar=("DOWN", "UP"),
                    help="EW-scheme uncertainty (default: config, none if absent)")
    ap.add_argument("--no-mc-stats", action="store_true", help="omit autoMCStats")
    args = ap.parse_args()

    dc = load_config(args.config)["datacards"] if args.config else {}
    lumi_lnN = args.lumi_lnN or dc.get("lumi_lnN", 1.001)
    ew = args.ew_lnN or dc.get("ew_lnN")
    mc_stats = (not args.no_mc_stats) and dc.get("auto_mc_stats", True)
    prefix = dc.get("region_prefix", "region_")

    recs = [load_record(p) for p in args.records]
    rec = set_normalization(merge_records(recs) if len(recs) > 1 else recs[0], args.norm_events)
    if args.threshold is not None:
        rec = recompute_cascade(rec, args.threshold)
    if rec["probs"] is None:
        raise SystemExit("the record has no multi-network output: regions are not defined")

    lumi_factor = 1.0 if args.lumi is None else args.lumi * 1e6 / rec["luminosity_pb"]
    lumi_ab = rec["luminosity_pb"] * lumi_factor / 1e6
    w = record_yield_weights(rec) * lumi_factor * args.scale
    w = np.where(rec["y_sb"] == 1, w * args.scale_signal, w * args.scale_background)

    sig, bkg = rec["signal_names"], rec["class_names"][-1]
    procs_all = sig + [bkg]
    systematics = [("lumi", "lnN", f"{lumi_lnN:.4f}")]
    if ew:
        systematics.append(("EW", "lnN", f"{ew[0]:.4f}/{ew[1]:.4f}"))
    header = (f"{rec['sample_name']}: yields at L = {lumi_ab:g} ab^-1 (w*L/N, N = {rec['phys_norm_events']}), "
              f"scale = {args.scale:g}, signal x{args.scale_signal:g}, background x{args.scale_background:g}, "
              + (f"cascade sb >= {rec['sb_threshold']:g}" if rec["apply_sb_cut"] else "multi network only"))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = {}
    for r, region_name in enumerate(sig):
        in_region = rec["class_final"] == r
        rates = {p: float(w[in_region & (rec["y_class"] == c)].sum()) for c, p in enumerate(procs_all)}
        n_mc = {p: int((in_region & (rec["y_class"] == c)).sum()) for c, p in enumerate(procs_all)}
        procs = [region_name] + [p for p in sig if p != region_name] + [bkg]
        ids = {region_name: 0, bkg: 1, **{p: -(i + 1) for i, p in enumerate(p for p in sig if p != region_name)}}
        write_card(out / f"datacard_{region_name}.txt", f"{prefix}{region_name}", procs, ids, rates,
                   systematics, mc_stats, header)
        table[region_name] = {"rates": rates, "n_mc": n_mc}
        print(f"[{region_name}] " + ", ".join(f"{p} = {rates[p]:.4g}" for p in procs))
    (out / "region_yields.json").write_text(json.dumps({"header": header, "regions": table}, indent=1))
    print(f"\nDatacards written to {out}")


if __name__ == "__main__":
    main()

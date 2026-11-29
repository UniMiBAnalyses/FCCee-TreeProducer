#!/usr/bin/env python3
"""
Cross section versus sqrt(s) for one scan CSV (output of xsec_scan.py).

The FCC-ee working points (special_label column) are drawn as markers; with
``--events`` a second y axis shows the expected number of events at those
points, N = sigma * L, using either a fixed luminosity (``--lumi``) or the
FCC-ee luminosity of each run (``--auto-lumi``).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from xsec_common import PB_TO_AB, SPECIAL_STYLE, fccee_lumi, load_process_labels, read_scan, unique_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", help="scan CSV file")
    p.add_argument("--xmin", type=float, default=None, help="lowest sqrt(s) shown [GeV]")
    p.add_argument("--xmax", type=float, default=None, help="highest sqrt(s) shown [GeV]")
    p.add_argument("--logy", action="store_true", help="logarithmic y axis")
    p.add_argument("--mode", choices=["points", "curve"], default="curve", help="grid drawn as points or line")
    p.add_argument("--units", choices=["pb", "ab"], default="ab", help="cross-section unit")
    p.add_argument("--events", action="store_true", help="right axis with expected events at the special points")
    p.add_argument("--lumi", type=float, default=None, help="integrated luminosity for --events [ab^-1]")
    p.add_argument("--auto-lumi", action="store_true", help="use the FCC-ee luminosity of each run")
    p.add_argument("--exclude-labels", nargs="*", default=["Z", "T"],
                   help="special points not drawn (default: Z, T)")
    p.add_argument("--processes", default=None, help="JSON with CSV-stem -> LaTeX process label")
    p.add_argument("--output", default=None, help="output file (default: next to the CSV)")
    p.add_argument("--show", action="store_true", help="also open the plot window")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.events and args.lumi is None and not args.auto_lumi:
        raise SystemExit("--events needs --lumi or --auto-lumi")

    scan = read_scan(args.csv, args.xmin, args.xmax, tuple(args.exclude_labels))
    to_unit = PB_TO_AB if args.units == "ab" else 1.0
    sigma = [s * to_unit for s in scan.sigma]
    error = [e * to_unit for e in scan.error]
    special_sigma = [s * to_unit for s in scan.special_sigma]

    fig, ax1 = plt.subplots(figsize=(10, 6))
    if args.mode == "points":
        ax1.errorbar(scan.energy, sigma, yerr=error, fmt="o", capsize=1, label="Cross section")
    else:
        ax1.plot(scan.energy, sigma, "-", linewidth=1.2, label="Cross section")

    ax1.set_xlabel(r"$\sqrt{s}$ [GeV]", fontsize=20)
    ax1.set_ylabel(rf"$\sigma$ [{args.units}]", fontsize=22)
    ax1.tick_params(axis="y", colors="blue", labelsize=20)
    ax1.tick_params(axis="x", labelsize=20)
    if args.logy:
        ax1.set_yscale("log")

    # Special points: on the cross-section axis, or as expected events on a twin axis.
    target = ax1
    if args.events:
        target = ax1.twinx()
    used = set()
    for e, s, label in zip(scan.special_energy, special_sigma, scan.special_label):
        if label not in SPECIAL_STYLE:
            continue
        text, color, marker = SPECIAL_STYLE[label]
        lumi = fccee_lumi(e) if args.auto_lumi else args.lumi
        # sigma is in the plotted unit: the event count needs it in ab
        y = s * (1.0 if args.units == "ab" else PB_TO_AB) * lumi if args.events else s
        if y <= 0:
            continue
        target.scatter(e, y, color=color, marker=marker, s=40, label=None if text in used else text)
        used.add(text)

    if args.events:
        target.set_ylabel("Expected events", fontsize=18, color="red")
        target.tick_params(axis="y", colors="red", labelsize=18)
        if args.logy:
            target.set_yscale("log")

    ax1.grid(True, which="both" if args.logy else "major", alpha=0.4)
    handles, labels = ax1.get_legend_handles_labels()
    if args.events:
        h2, l2 = target.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
    ax1.legend(handles, labels, loc="upper left", fontsize=22, frameon=False)

    process = load_process_labels(args.processes).get(scan.name)
    title = "Cross section vs centre of mass energy"
    title += f"\n${process}$" if process else f" ({scan.name})"
    ax1.set_title(title, fontsize=22)
    fig.tight_layout()

    if args.output:
        out = Path(args.output)
    else:
        suffix = ("_log" if args.logy else "") + ("_ev" if args.events else "")
        out = unique_path(Path(args.csv).with_name(f"{scan.name}{suffix}.pdf"))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"Plot saved as {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()

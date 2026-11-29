#!/usr/bin/env python3
"""
Cross section versus sqrt(s) for several processes on the same canvas.

Each CSV (output of xsec_scan.py) is drawn as a line on the left axis; the
expected number of events at the selected FCC-ee working points (default: ZH
and ttbar runs, with the FCC-ee luminosity of each run) is drawn on the right
axis with the same colour as its process.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from xsec_common import PB_TO_AB, fccee_lumi, load_process_labels, read_scan

MARKERS = {"Z+H": "o", "2T": "s", "2W": "^", "Z": "v", "T": "D"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="scan CSV files")
    p.add_argument("--logy", action="store_true", help="logarithmic y axes")
    p.add_argument("--points", nargs="*", default=["Z+H", "2T"],
                   help="special points shown as expected events (default: Z+H 2T)")
    p.add_argument("--processes", default=None, help="JSON with CSV-stem -> LaTeX process label")
    p.add_argument("--output", default="xsec_multi.pdf", help="output file")
    p.add_argument("--show", action="store_true", help="also open the plot window")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    labels = load_process_labels(args.processes)
    colors = itertools.cycle(plt.cm.tab10.colors)

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()
    shown_points = set()

    for path in args.files:
        scan = read_scan(path)
        color = next(colors)
        process = labels.get(scan.name, scan.name)
        ax1.plot(scan.energy, [s * PB_TO_AB for s in scan.sigma], "-", color=color, linewidth=1.8,
                 label=rf"$\sigma\;({process})$")
        for e, s, lab in zip(scan.special_energy, scan.special_sigma, scan.special_label):
            if lab not in args.points:
                continue
            n_events = s * PB_TO_AB * fccee_lumi(e)
            ax2.scatter(e, n_events, color=color, marker=MARKERS.get(lab, "o"), s=40)
            shown_points.add((lab, e))

    ax1.set_xlabel(r"$\sqrt{s}$ [GeV]", fontsize=14)
    ax1.set_ylabel(r"$\sigma$ [ab]", fontsize=14)
    ax2.set_ylabel("Expected events", fontsize=14)
    if args.logy:
        ax1.set_yscale("log")
        ax2.set_yscale("log")
    ax1.grid(True, which="both" if args.logy else "major", alpha=0.4)

    # Legend: one entry per process, plus a grey key for each working point.
    handles, texts = ax1.get_legend_handles_labels()
    for lab, e in sorted(shown_points, key=lambda t: t[1]):
        handles.append(Line2D([], [], color="gray", marker=MARKERS.get(lab, "o"), linestyle="None", markersize=7))
        texts.append(f"{e:g} GeV (events)")
    ax1.legend(handles, texts, loc="upper left")

    ax1.set_title("Cross section and expected events vs energy", fontsize=16)
    fig.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"Plot saved as {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()

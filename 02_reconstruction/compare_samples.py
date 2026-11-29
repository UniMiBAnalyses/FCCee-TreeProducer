#!/usr/bin/env python3
r"""
Compare two samples of the same final state (e.g. inclusive generation vs MadSpin decays).

Outputs (in --out):

* ``event_yields.pdf/.csv``           expected yield of every process in the two samples, with
                                      their ratio and pull (A - B) / sqrt(err_A^2 + err_B^2);
* ``<var>_overlayed_norm.pdf``        shapes normalised to unit area (A solid, B dashed);
* ``<var>_overlayed_yields.pdf``      expected yields with statistical bands;
* ``<var>_comparison.csv``            binned contents and errors of both samples.

Under- and overflows are added to the first and last bin. Yields: w * L / N with N the
number of entries of each file, or ``--norm-events-a/-b`` (e.g. when the file contains only
the events of one final state of a larger generation).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_common import Processes, Sample, auto_edges, load_json, lumi_text, safe_name, select_variables


def process_list(a: Sample, b: Sample, procs: Processes, only):
    present = set(np.unique(a.kind)) | set(np.unique(b.kind))
    codes = [c for c in procs.order if c in present] + sorted(present - set(procs.order))
    return [(c, procs.names.get(c, str(c)), procs.colors.get(c)) for c in codes
            if not only or procs.names.get(c, str(c)) in only]


def yield_plot(a, b, labels, plist, out: Path, lumi_pb) -> None:
    """Expected yield of every process in the two samples, with ratio and pull (plot + CSV)."""
    rows = []
    for code, name, _ in plist:
        wa, wb = a.weights[a.kind == code], b.weights[b.kind == code]
        ya, yb, ea, eb = wa.sum(), wb.sum(), np.sqrt((wa ** 2).sum()), np.sqrt((wb ** 2).sum())
        den = np.hypot(ea, eb)
        ratio = ya / yb if yb > 0 else np.nan
        rows.append({"process": name, f"yield_{labels[0]}": ya, f"error_{labels[0]}": ea,
                     f"yield_{labels[1]}": yb, f"error_{labels[1]}": eb,
                     "pull": (ya - yb) / den if den > 0 else 0.0, "ratio": ratio,
                     "ratio_error": ratio * np.hypot(ea / ya, eb / yb) if ya > 0 and yb > 0 else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(out / "event_yields.csv", index=False)
    if df.empty:
        return

    x = np.arange(len(df) + 1)
    centres = x[:-1] + 0.5
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 9), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    for lab, color, ls in ((labels[0], "navy", "-"), (labels[1], "dodgerblue", "--")):
        ax1.stairs(df[f"yield_{lab}"], x, color=color, linestyle=ls, linewidth=2.2, label=lab)
        ax1.errorbar(centres, df[f"yield_{lab}"], yerr=df[f"error_{lab}"], fmt="none", color=color)
    ax1.set_yscale("log")
    pos = df[[f"yield_{labels[0]}", f"yield_{labels[1]}"]].to_numpy()
    pos = pos[pos > 0]
    if pos.size:
        ax1.set_ylim(pos.min() * 0.05, pos.max() * 120)
    for xc, (_, r) in zip(centres, df.iterrows()):
        top = max(r[f"yield_{labels[0]}"], r[f"yield_{labels[1]}"], 0.1) * 2.5
        ax1.text(xc, top, f"{labels[0]}: {r[f'yield_{labels[0]}']:.2g}\n{labels[1]}: {r[f'yield_{labels[1]}']:.2g}\n"
                 f"Pull: {r.pull:+.1f}", ha="center", va="bottom", fontsize=12, fontweight="bold",
                 color="firebrick" if abs(r.pull) > 2 else "black")
    ax1.set_ylabel("Expected events")
    ax1.legend(frameon=False, ncol=2, loc="upper right")
    ax1.set_title(a.title, pad=55)
    fig.text(0.88, 0.89, lumi_text(lumi_pb), ha="right", va="top", fontsize=13)
    ax2.errorbar(centres, df.ratio, yerr=df.ratio_error, fmt="o", color="black", capsize=3)
    ax2.axhline(1.0, color="gray", ls="--")
    ax2.set_ylabel(f"{labels[0]} / {labels[1]}", fontsize=14)
    ax2.set_xticks(centres, df.process)
    ax2.set_ylim(0.4, 1.6)
    ax2.grid(True, alpha=0.2)
    fig.subplots_adjust(top=0.82, bottom=0.12, left=0.12, right=0.9, hspace=0.08)
    fig.savefig(out / "event_yields.pdf")
    plt.close(fig)


def variable_plots(a, b, labels, plist, var, axis_labels, out: Path, bins, lumi_pb, value_range) -> None:
    """Normalised and yield overlays of one variable for the two samples (plots + CSV)."""
    xa, xb = a.variable(var), b.variable(var)
    fa, fb = np.isfinite(xa), np.isfinite(xb)
    edges = auto_edges([xa[fa], xb[fb]], bins, value_range, (0.1, 99.9))
    width = np.diff(edges)
    clip = lambda v: np.clip(v, edges[0], edges[-1])           # under/overflow in the edge bins
    table = {"bin_low": edges[:-1], "bin_high": edges[1:]}
    xlabel = axis_labels.get(var, var)

    figs = {kind: plt.subplots(figsize=(11, 7.5)) for kind in ("norm", "yields")}
    drawn = False
    for code, name, color in plist:
        for s, x, f, lab, ls, alpha in ((a, xa, fa, labels[0], "-", 0.2), (b, xb, fb, labels[1], "--", 0.15)):
            m = (s.kind == code) & f
            if not m.any():
                continue
            h, _ = np.histogram(clip(x[m]), edges, weights=s.weights[m])
            e = np.sqrt(np.histogram(clip(x[m]), edges, weights=s.weights[m] ** 2)[0])
            tot = s.weights[m].sum()
            key = f"{safe_name(name)}_{safe_name(lab)}"
            table[f"{key}_value"], table[f"{key}_error"] = h, e
            if tot > 0:
                figs["norm"][1].stairs(h / (tot * width), edges, color=color, ls=ls, lw=1.8, label=f"{name} {lab}")
            ax = figs["yields"][1]
            ax.stairs(h, edges, color=color, ls=ls, lw=1.8, label=f"{name} {lab} ({tot:.2f})")
            ax.stairs(h + e, edges, baseline=np.maximum(h - e, 0), fill=True, color=color, alpha=alpha, lw=0)
            drawn = True
    if not drawn:
        for fig, _ in figs.values():
            plt.close(fig)
        return
    for kind, (fig, ax) in figs.items():
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Normalised events" if kind == "norm" else "Expected events / bin")
        ax.set_title(f"{xlabel} ({'normalised' if kind == 'norm' else 'yields'})", fontsize=20)
        ax.text(0.5, 1.07, a.title, transform=ax.transAxes, ha="center", va="bottom", fontsize=15)
        ax.set_xlim(edges[0], edges[-1])
        ax.grid(True, alpha=0.12)
        ax.legend(ncol=2, fontsize=12, frameon=False, loc="upper right")
        fig.text(0.82, 0.95, lumi_text(lumi_pb), ha="center", va="top", fontsize=13)
        fig.subplots_adjust(right=0.9, top=0.87)
        fig.savefig(out / f"{var}_overlayed_{'norm' if kind == 'norm' else 'yields'}.pdf")
        plt.close(fig)
    pd.DataFrame(table).to_csv(out / f"{var}_comparison.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file_a", help="first sample (solid lines)")
    ap.add_argument("file_b", help="second sample (dashed lines)")
    ap.add_argument("--labels", nargs=2, default=["A", "B"], help="names of the two samples")
    ap.add_argument("--out", default=None, help="output directory (default: <file_a stem>_comparison)")
    ap.add_argument("--tree", default="Events")
    ap.add_argument("--variables", nargs="*", default=None, help="variables or patterns (default: common branches)")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--processes", nargs="*", default=None, help="process names drawn (default: all)")
    ap.add_argument("--merge", nargs="*", default=[], metavar="FROM:TO")
    ap.add_argument("--merge-preset", nargs="*", default=[])
    ap.add_argument("--bins", type=int, default=15)
    ap.add_argument("--range", nargs=2, type=float, default=None, help="fixed x range for every variable")
    ap.add_argument("--lumi", type=float, default=10.8, help="integrated luminosity [ab^-1]")
    ap.add_argument("--norm-events-a", type=int, default=None)
    ap.add_argument("--norm-events-b", type=int, default=None)
    ap.add_argument("--processes-file", default=None)
    ap.add_argument("--labels-file", default=None)
    ap.add_argument("--style", choices=["cms", "plain"], default="cms")
    args = ap.parse_args()

    if args.style == "cms":
        import mplhep as hep
        hep.style.use("CMS")
    procs = Processes.load(args.processes_file)
    merge = Processes.merge_map(args.processes_file, args.merge_preset, args.merge)
    lumi_pb = args.lumi * 1e6
    a = Sample.open(args.file_a, args.tree, lumi_pb, args.norm_events_a, merge)
    b = Sample.open(args.file_b, args.tree, lumi_pb, args.norm_events_b, merge)
    out = Path(args.out or f"{a.name}_comparison")
    out.mkdir(parents=True, exist_ok=True)
    plist = process_list(a, b, procs, args.processes)
    axis_labels = load_json(args.labels_file, "variable_labels.json")

    yield_plot(a, b, args.labels, plist, out, lumi_pb)
    common = [v for v in a.branches if v in set(b.branches)]
    for var in select_variables(common, args.variables, args.exclude):
        variable_plots(a, b, args.labels, plist, var, axis_labels, out, args.bins, lumi_pb, args.range)
    print(f"Comparison written to {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Distributions of the kinematic variables of reconstructed samples, per generator process.

For every file and every variable (all branches, or those selected with --variables):

* ``<var>_stacked.pdf``    expected yields stacked by process, with the statistical band;
* ``<var>_overlayed.pdf``  shapes normalised to unit area, one line per process;
* ``<var>_stacked.csv`` / ``<var>_overlayed.csv``  the binned contents and errors of the plots.

Yields: w * L / N with N the number of events of the file (``--norm-events`` if the file
contains only part of the generated events). Processes can be merged (``--merge``,
``--merge-preset``), restricted (``--processes``) and split into same-/different-flavour
lepton pairs (``--split-flavour``, needs the is_os_sf / is_os_df branches).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_common import Processes, Sample, auto_edges, load_json, lumi_text, safe_name, select_variables


def lighter(color: str, amount: float = 0.45) -> tuple:
    c = np.array(mcolors.to_rgb(color or "C0"))
    return tuple(c + (1 - c) * amount)


def groups_of(sample: Sample, procs: Processes, only: list[str] | None, split_flavour: bool):
    """(label, colour, event mask) for every process drawn, in drawing order."""
    out = []
    present = set(np.unique(sample.kind))
    codes = [c for c in procs.order if c in present] + sorted(present - set(procs.order))
    sf = df = None
    if split_flavour:
        if not {"is_os_sf", "is_os_df"} <= set(sample.branches):
            raise SystemExit(f"{sample.name}: --split-flavour needs the is_os_sf and is_os_df branches")
        sf = sample.variable("is_os_sf") > 0.5
        df = sample.variable("is_os_df") > 0.5
    for code in codes:
        name = procs.names.get(code, str(code))
        if only and name not in only:
            continue
        color = procs.colors.get(code)
        mask = sample.kind == code
        if split_flavour:
            out += [(f"SF {name}", color, mask & sf), (f"DF {name}", lighter(color), mask & df)]
        else:
            out.append((name, color, mask))
    return out


def draw(sample: Sample, var: str, groups, labels: dict, out_dir: Path, bins: int, lumi_pb: float) -> None:
    """Stacked-yield and unit-area plots of one variable, with the CSV of their bin contents."""
    x = sample.variable(var)
    finite = np.isfinite(x)
    data = [(lab, col, x[m & finite], sample.weights[m & finite]) for lab, col, m in groups]
    data = [d for d in data if len(d[2])]
    if not data:
        return
    edges = auto_edges([d[2] for d in data], bins)
    width = np.diff(edges)
    xlabel = labels.get(var, var)
    table_s = {"bin_low": edges[:-1], "bin_high": edges[1:], "bin_center": 0.5 * (edges[1:] + edges[:-1])}
    table_o = dict(table_s)

    # ---- stacked yields ----
    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.hist([d[2] for d in data], bins=edges, weights=[d[3] for d in data], stacked=True,
            color=[d[1] for d in data], histtype="stepfilled", alpha=0.9, edgecolor="black", linewidth=0.6,
            label=[f"{d[0]} ({d[3].sum():.2f})" for d in data])        # legend: total yield, also outside the range
    total, var2 = np.zeros(len(width)), np.zeros(len(width))
    for lab, _, v, w in data:
        h, _ = np.histogram(v, edges, weights=w)
        h2, _ = np.histogram(v, edges, weights=w ** 2)
        total, var2 = total + h, var2 + h2
        table_s[f"{safe_name(lab)}_value"], table_s[f"{safe_name(lab)}_error"] = h, np.sqrt(h2)
    err = np.sqrt(var2)
    table_s["total_value"], table_s["total_error"] = total, err
    ax.bar(edges[:-1], 2 * err, width=width, bottom=total - err, align="edge", color="gray", alpha=0.4,
           hatch="///", linewidth=0, label="Stat. unc.")
    finish(ax, fig, xlabel, "Expected events", sample.title, lumi_pb, edges)
    fig.savefig(out_dir / f"{var}_stacked.pdf")
    plt.close(fig)
    pd.DataFrame(table_s).to_csv(out_dir / f"{var}_stacked.csv", index=False)

    # ---- normalised shapes ----
    fig, ax = plt.subplots(figsize=(11, 7.5))
    for lab, col, v, w in data:
        tot = w.sum()
        if tot <= 0:
            continue
        h, _ = np.histogram(v, edges, weights=w)
        h2, _ = np.histogram(v, edges, weights=w ** 2)
        ax.stairs(h / (tot * width), edges, color=col, linewidth=1.8, label=f"{lab} ({tot:.1f})")
        key = safe_name(lab)
        table_o[f"{key}_value"], table_o[f"{key}_error"] = h / (tot * width), np.sqrt(h2) / (tot * width)
        table_o[f"{key}_raw"], table_o[f"{key}_raw_error"] = h, np.sqrt(h2)
    finish(ax, fig, xlabel, "Normalised events", sample.title, lumi_pb, edges)
    fig.savefig(out_dir / f"{var}_overlayed.pdf")
    plt.close(fig)
    pd.DataFrame(table_o).to_csv(out_dir / f"{var}_overlayed.csv", index=False)


def finish(ax, fig, xlabel, ylabel, subtitle, lumi_pb, edges):
    """Common axis labels, titles, legend and luminosity text of the kinematic plots."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(xlabel, fontsize=22)
    ax.text(0.5, 1.07, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=16)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_axisbelow(True)
    ax.grid(True, alpha=0.12)
    ax.legend(ncol=2, fontsize=13, frameon=False, loc="upper right")
    fig.text(0.82, 0.95, lumi_text(lumi_pb), ha="center", va="top", fontsize=13)
    fig.subplots_adjust(right=0.9, top=0.87)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="reconstructed ROOT files (reconstruct.py output)")
    ap.add_argument("--out", default="plots", help="output directory (one sub-directory per file)")
    ap.add_argument("--tree", default="Events")
    ap.add_argument("--variables", nargs="*", default=None, help="variables or patterns (default: all branches)")
    ap.add_argument("--exclude", nargs="*", default=[], help="variables / patterns not drawn")
    ap.add_argument("--processes", nargs="*", default=None, help="process names drawn (default: all)")
    ap.add_argument("--merge", nargs="*", default=[], metavar="FROM:TO", help="draw code FROM as code TO, e.g. -4:-3")
    ap.add_argument("--merge-preset", nargs="*", default=[], help="merge presets of processes.json (e.g. higgs, bkg)")
    ap.add_argument("--split-flavour", action="store_true", help="split every process into SF / DF lepton pairs")
    ap.add_argument("--bins", type=int, default=20)
    ap.add_argument("--lumi", type=float, default=10.8, help="integrated luminosity [ab^-1]")
    ap.add_argument("--norm-events", type=int, default=None, help="generated events N of the yields (default: entries)")
    ap.add_argument("--processes-file", default=None, help="process definitions (default: processes.json)")
    ap.add_argument("--labels-file", default=None, help="axis labels (default: variable_labels.json)")
    ap.add_argument("--style", choices=["cms", "plain"], default="cms", help="mplhep CMS style or plain matplotlib")
    args = ap.parse_args()

    if args.style == "cms":
        import mplhep as hep
        hep.style.use("CMS")
    procs = Processes.load(args.processes_file)
    merge = Processes.merge_map(args.processes_file, args.merge_preset, args.merge)
    labels = load_json(args.labels_file, "variable_labels.json")
    lumi_pb = args.lumi * 1e6

    for path in args.files:
        sample = Sample.open(path, args.tree, lumi_pb, args.norm_events, merge)
        out_dir = Path(args.out) / sample.name
        out_dir.mkdir(parents=True, exist_ok=True)
        groups = groups_of(sample, procs, args.processes, args.split_flavour)
        variables = select_variables(sample.branches, args.variables, args.exclude)
        print(f"{path}: {len(variables)} variables, processes {[g[0] for g in groups]} -> {out_dir}")
        for var in variables:
            draw(sample, var, groups, labels, out_dir, args.bins, lumi_pb)


if __name__ == "__main__":
    main()

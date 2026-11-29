#!/usr/bin/env python3
"""
kinematic_datacards.py
=====================
From flat TTrees of kinematic variables (one row per event, with an event-type branch and a
physical weight branch) to Combine datacards, to compute the expected significance WITHOUT a NN.

Four modes (set "mode" in the JSON config, or --mode):

  bins   Histogram of ONE variable (after an optional preselection). Every histogram bin is a channel.
         Output format:
           "counting"  one text datacard with all bins as channels (same structure as one card per
                       NN region, merged), MC statistical uncertainty as lnN per (bin, process);
           "shapes"    one datacard with one channel + shapes.root with one TH1 per process
                       (with Sumw2) and, if "mc_stat" is true, `autoMCStats`.
         The two formats give the same likelihood up to the treatment of the MC statistical error.

  cut    Cut-based analysis: you define regions with boolean expressions; every region is a counting
         channel. One card per region (optional) + one combined card.

  scan   Helper to CHOOSE the cuts: scans all windows [lo, hi) of one variable, ranks them by Asimov
         significance, requires a minimum number of raw MC background events, and (optionally)
         re-evaluates the best windows on the other half of the events to expose over-tuning.

  rank   Looks at ALL the variables of the files, one at a time, FOR EACH SIGNAL LABEL (signal = that label,
         background = all the other labels) and ranks them by expected significance: Z_shape (every bin of
         the variable used) and Z_cut (best single window, validated on the other half of the events).
         It then writes the datacards of the best variable of every signal (rank.cards_top), and, if the
         "cutflow" block is present, applies a greedy sequence of validated cuts, refines them iteratively
         (optimisation / validation / test split of the events) and writes a cut-and-count card.

Yield of every event: Weight * lumi_pb / total_events   (as in the existing plots), times an optional
per-process "scale" (e.g. a branching-ratio correction factor).

Usage:
    python kinematic_datacards.py config.json [--mode bins|cut|scan|rank] [--format counting|shapes]
                                         [--signal PROC [PROC ...]] [--lumi PB] [--outdir DIR]

Expressions (preselection, variable, cuts) are Python/numpy expressions on the branch names, where
every character that is not a letter/digit/underscore is replaced by "_" (branch "m recoil H" ->
m_recoil_H). Use & | ~ for and/or/not, with parentheses. Available functions: abs, sqrt, log, exp,
sin, cos, minimum, maximum.

The datacards are for the EXPECTED significance (Asimov):
    combine -M Significance datacard.txt -t -1 --expectSignal=1
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import uproot

SAFE = {
    "abs": np.abs, "sqrt": np.sqrt, "log": np.log, "exp": np.exp,
    "sin": np.sin, "cos": np.cos, "minimum": np.minimum, "maximum": np.maximum,
}
SEP = "-" * 100


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def sanitize(name):
    return re.sub(r"\W", "_", name)


def asimov_z(s, b):
    """Expected significance, Asimov: sqrt(2((s+b)ln(1+s/b) - s)). NaN where b<=0 or s<=0."""
    s = np.asarray(s, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = (s > 0) & (b > 0)
    z = np.full(np.broadcast(s, b).shape, np.nan)
    sv, bv = np.broadcast_to(s, z.shape)[ok], np.broadcast_to(b, z.shape)[ok]
    z[ok] = np.sqrt(2.0 * ((sv + bv) * np.log1p(sv / bv) - sv))
    return z


def evaluate(expr, variables):
    try:
        return eval(expr, {"__builtins__": {}}, {**SAFE, **variables})
    except NameError as e:
        sys.exit(f"ERROR in expression '{expr}': {e}\n  available names: {sorted(variables)}")


def tokens_of(exprs):
    out = set()
    for e in exprs:
        out |= set(re.findall(r"[A-Za-z_]\w*", e or ""))
    return out


# ----------------------------------------------------------------------------
# data loading
# ----------------------------------------------------------------------------
def load_data(cfg, tokens):
    kb, wb = cfg["kind_branch"], cfg["weight_branch"]
    kinds, weights, var_parts = [], [], []
    for s in cfg["samples"]:
        if "total_events" not in s:
            sys.exit(f"ERROR: sample {s['file']} needs 'total_events' (number of events GENERATED in that run)")
        tree = uproot.open(s["file"])[cfg["tree"]]
        n_gen = float(s["total_events"])
        kind = tree[kb].array(library="np")
        wraw = tree[wb].array(library="np")
        print(f"  {s['file']}: {len(kind)} entries | sum({wb})/total_events = {wraw.sum() / n_gen:.6g} pb "
              f"(should match the MG5 cross section if the file contains all the generated events)")
        part = {}
        for key in tree.keys():
            sk = sanitize(key)
            if sk in tokens and sk not in part:
                part[sk] = tree[key].array(library="np")
        kinds.append(kind)
        weights.append(wraw * cfg["lumi_pb"] / n_gen)
        var_parts.append(part)
    names = set.intersection(*[set(p) for p in var_parts]) if var_parts else set()
    variables = {n: np.concatenate([p[n] for p in var_parts]) for n in names}
    return np.concatenate(kinds), np.concatenate(weights), variables


# ----------------------------------------------------------------------------
# regions and yields
# ----------------------------------------------------------------------------
def make_edges(b):
    if "edges" in b:
        return np.asarray(b["edges"], dtype=float)
    return np.linspace(b["range"][0], b["range"][1], int(b["nbins"]) + 1)


def build_regions(cfg, variables, n_events):
    pre = np.ones(n_events, dtype=bool)
    if cfg.get("preselection"):
        pre = np.asarray(evaluate(cfg["preselection"], variables), dtype=bool)
    mode = cfg["mode"]
    regions, edges = {}, None
    if mode == "bins":
        b = cfg["bins"]
        x = np.asarray(evaluate(b["variable"], variables), dtype=float)
        edges = make_edges(b)
        nb = len(edges) - 1
        if b.get("overflow", False):          # fold under/overflow into the first/last bin
            x = np.clip(x, edges[0], np.nextafter(edges[-1], -np.inf))
        idx = np.digitize(x, edges) - 1       # -1: underflow, nb: overflow (NaN also ends up out of range)
        base = sanitize(b["variable"])
        for i in range(nb):
            regions[f"{base}_b{i + 1}"] = pre & (idx == i)
    elif mode == "cut":
        for name, expr in cfg["regions"].items():
            regions[sanitize(name)] = pre & np.asarray(evaluate(expr, variables), dtype=bool)
        tot = sum(m.astype(int) for m in regions.values())
        if np.any(tot > 1):
            print(f"WARNING: {int((tot > 1).sum())} events fall in more than one region: the channels of the "
                  f"combined card would not be independent. Make the regions mutually exclusive.")
    return regions, edges


def compute_table(regions, proc_masks, w, procs):
    table = {}
    for r, rm in regions.items():
        table[r] = {}
        for p, pm in proc_masks.items():
            m = rm & pm
            sc = procs[p].get("scale", 1.0)
            table[r][p] = (int(m.sum()), float(w[m].sum()) * sc, float(np.sqrt((w[m] ** 2).sum())) * sc)
    return table


def summarize(table, procs, signals, min_raw, verbose=True):
    bkgs = [p for p in procs if p not in signals]
    rows, zs, zsb = [], [], []
    if verbose:
        print(f"\n{'region':<28}{'S':>12}{'B':>12}{'B_raw':>9}{'S/sqrtB':>10}{'Z_Asimov':>10}")
    for r, t in table.items():
        s = sum(t[p][1] for p in signals)
        b = sum(t[p][1] for p in bkgs)
        braw = sum(t[p][0] for p in bkgs)
        sb = s / np.sqrt(b) if b > 0 else np.nan
        z = float(asimov_z(s, b))
        flag = "  <-- low bkg MC stat" if braw < min_raw else ""
        if verbose:
            print(f"{r:<28}{s:>12.4g}{b:>12.4g}{braw:>9d}{sb:>10.3f}{z:>10.3f}{flag}")
        rows.append((r, s, b, braw, sb, z))
        if not np.isnan(z):
            zs.append(z)
        if not np.isnan(sb):
            zsb.append(sb)
    if verbose:
        print(f"{'TOTAL (quadrature)':<28}{'':>12}{'':>12}{'':>9}{np.sqrt(np.sum(np.square(zsb))):>10.3f}"
              f"{np.sqrt(np.sum(np.square(zs))):>10.3f}")
    low = [(r, p) for r, t in table.items() for p in procs if 0 < t[p][0] < min_raw]
    if low and verbose:
        print(f"WARNING: {len(low)} (region, process) pairs have fewer than {min_raw} raw MC events "
              f"(first ones: {low[:5]}): their statistical uncertainty is large and lnN is only a crude description.")
    return rows


# ----------------------------------------------------------------------------
# datacard writers
# ----------------------------------------------------------------------------
def proc_ids(procs, signals):
    ids, k = {}, 0
    for p in [p for p in procs if p in signals]:
        ids[p] = -k
        k += 1
    for k, p in enumerate([p for p in procs if p not in signals]):
        ids[p] = k + 1
    return ids


def syst_lines(systs, cols):
    out = []
    for s in systs:
        targets = s.get("processes", "all")
        vals = [str(s["value"]) if (targets == "all" or p in targets) else "-" for _, p in cols]
        out.append(f"{s['name']} lnN " + " ".join(vals))
    return out


def write_counting_card(path, bins, table, procs, signals, systs, mc_stat):
    """Counting-experiment datacard with one bin per region; returns False if there is no signal."""
    order = [p for p in procs if p in signals] + [p for p in procs if p not in signals]
    ids = proc_ids(procs, signals)
    cols = [(b, p) for b in bins for p in order if table[b][p][1] > 0]
    active = [b for b in bins if any(c[0] == b for c in cols)]
    if not any(p in signals for _, p in cols):
        print(f"  (skipping {Path(path).name}: no signal yield)")
        return False
    L = [f"imax {len(active)}  number of channels", "jmax *  number of backgrounds",
         "kmax *  number of nuisance parameters", SEP,
         "bin          " + " ".join(active),
         "observation  " + " ".join(f"{sum(table[b][p][1] for p in order):.6g}" for b in active),
         SEP,
         "bin      " + " ".join(b for b, _ in cols),
         "process  " + " ".join(p for _, p in cols),
         "process  " + " ".join(str(ids[p]) for _, p in cols),
         "rate     " + " ".join(f"{table[b][p][1]:.6g}" for b, p in cols),
         SEP]
    L += syst_lines(systs, cols)
    if mc_stat:
        for k, (b, p) in enumerate(cols):
            _, y, e = table[b][p]
            if e / y < 1e-6:
                continue
            vals = ["-"] * len(cols)
            vals[k] = f"{1 + e / y:.4f}"
            L.append(f"mcstat_{b}_{p} lnN " + " ".join(vals))
    Path(path).write_text("\n".join(L) + "\n")
    return True


def make_hist(edges, values, errors):
    try:
        import boost_histogram as bh
    except ImportError:
        sys.exit("ERROR: format 'shapes' needs boost-histogram:  pip install boost-histogram")
    h = bh.Histogram(bh.axis.Variable(edges), storage=bh.storage.Weight())
    v = h.view(flow=False)
    v["value"] = values
    v["variance"] = np.square(errors)
    return h


def write_shape_files(outdir, edges, bins, table, procs, signals, systs, mc_stat, chan="SR"):
    """shapes.root and the shape datacard of the binned variable; returns False if there is no signal."""
    order = [p for p in procs if p in signals] + [p for p in procs if p not in signals]
    ids = proc_ids(procs, signals)
    active = [p for p in order if sum(table[b][p][1] for b in bins) > 0]
    if not any(p in signals for p in active):
        print("  (skipping shape card: no signal yield)")
        return False
    tot_v, tot_var = np.zeros(len(bins)), np.zeros(len(bins))
    with uproot.recreate(Path(outdir) / "shapes.root") as f:
        for p in active:
            vals = np.array([table[b][p][1] for b in bins])
            errs = np.array([table[b][p][2] for b in bins])
            f[p] = make_hist(edges, vals, errs)
            tot_v += vals
            tot_var += errs ** 2
        f["data_obs"] = make_hist(edges, tot_v, np.sqrt(tot_var))
    cols = [(chan, p) for p in active]
    L = ["imax 1  number of channels", "jmax *  number of backgrounds",
         "kmax *  number of nuisance parameters", SEP,
         "shapes * * shapes.root $PROCESS $PROCESS_$SYSTEMATIC", SEP,
         f"bin          {chan}", "observation  -1", SEP,
         "bin      " + " ".join(chan for _ in active),
         "process  " + " ".join(active),
         "process  " + " ".join(str(ids[p]) for p in active),
         "rate     " + " ".join("-1" for _ in active), SEP]
    L += syst_lines(systs, cols)
    if mc_stat:
        L.append("* autoMCStats 0 1")
    (Path(outdir) / "datacard_shapes.txt").write_text("\n".join(L) + "\n")
    return True


def write_csv(path, table, procs):
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["region", "process", "n_raw", "yield", "stat_err"])
        for r, t in table.items():
            for p in procs:
                wr.writerow([r, p, t[p][0], f"{t[p][1]:.8g}", f"{t[p][2]:.8g}"])


# ----------------------------------------------------------------------------
# cards production (used by the modes bins / cut and by the automatic cards of rank)
# ----------------------------------------------------------------------------
def produce_cards(cfg, variables, w, procs, signals, proc_masks, n_events, out, verbose=True):
    """Region yields, yields.csv and the datacards of one configuration."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    regions, edges = build_regions(cfg, variables, n_events)
    table = compute_table(regions, proc_masks, w, procs)
    rows = summarize(table, procs, signals, cfg["min_raw_warn"], verbose)
    write_csv(out / "yields.csv", table, procs)

    systs, mc_stat, mode = cfg["systematics"], cfg["mc_stat"], cfg["mode"]
    names = list(regions)
    cmds = []
    if mode == "bins" and cfg["format"] == "shapes":
        if write_shape_files(out, edges, names, table, procs, signals, systs, mc_stat):
            cmds.append(("datacard_shapes.txt", "shapes"))
    else:
        if write_counting_card(out / "datacard_combined.txt", names, table, procs, signals, systs, mc_stat):
            cmds.append(("datacard_combined.txt", "combined"))
        if mode == "cut" and cfg.get("per_region_cards", True):
            for r in names:
                if write_counting_card(out / f"datacard_{r}.txt", [r], table, procs, signals, systs, mc_stat):
                    cmds.append((f"datacard_{r}.txt", r))
    sh = ["#!/bin/bash", "# expected significance (Asimov dataset, signal strength r=1)"]
    for card, tag in cmds:
        sh.append(f"combine -M Significance {card} -t -1 --expectSignal=1 -n _{tag}")
    (out / "run_combine.sh").write_text("\n".join(sh) + "\n")
    if verbose:
        print(f"\nWritten in {out}/: " + ", ".join([c for c, _ in cmds] + ["yields.csv", "run_combine.sh"]
                                                  + (["shapes.root"] if cfg["format"] == "shapes" and mode == "bins" else [])))
        print("Check the cards first with:  text2workspace.py <card>   (then run run_combine.sh)")
    return rows


# ----------------------------------------------------------------------------
# cut scan
# ----------------------------------------------------------------------------
def run_scan(cfg, variables, kind, w, procs, signals, proc_masks, n_events):
    """Best [lo, hi) windows of one variable by Asimov significance (optimised on even, validated on odd events)."""
    sc = cfg["scan"]
    var = sc["variable"]
    lo, hi = sc["range"]
    n = int(sc.get("n", 40))
    min_raw = int(sc.get("min_bkg_raw", 20))
    top = int(sc.get("top", 10))
    validate = bool(sc.get("validate", True))
    edges = np.linspace(lo, hi, n + 1)
    pre = np.ones(n_events, dtype=bool)
    if cfg.get("preselection"):
        pre = np.asarray(evaluate(cfg["preselection"], variables), dtype=bool)
    x = np.asarray(evaluate(var, variables), dtype=float)
    idx = np.digitize(np.clip(x, lo, np.nextafter(hi, -np.inf)), edges) - 1   # under/overflow folded in
    valid = pre & np.isfinite(x)
    sig = np.zeros(n_events, dtype=bool)
    bkg = np.zeros(n_events, dtype=bool)
    scale = np.ones(n_events)
    for p, pm in proc_masks.items():
        (sig if p in signals else bkg)[pm] = True
        scale[pm] = procs[p].get("scale", 1.0)
    wt = w * scale
    half = (np.arange(n_events) % 2 == 0)
    parts = {"all": np.ones(n_events, dtype=bool)}
    if validate:
        parts = {"train": half, "valid": ~half}

    def cum(mask, weights):
        h = np.bincount(idx[valid & mask], weights=weights[valid & mask], minlength=n)
        return np.concatenate([[0.0], np.cumsum(h)])

    stats = {}
    for name, part in parts.items():
        f = 2.0 if validate else 1.0                      # each half carries half of the events
        stats[name] = dict(S=f * cum(sig & part, wt), B=f * cum(bkg & part, wt),
                           R=cum(bkg & part, np.ones(n_events)))
    ii, jj = np.triu_indices(n + 1, k=1)
    first = list(parts)[0]
    s = stats[first]["S"][jj] - stats[first]["S"][ii]
    b = stats[first]["B"][jj] - stats[first]["B"][ii]
    r = stats[first]["R"][jj] - stats[first]["R"][ii]
    z = asimov_z(s, b)
    z[(r < min_raw) | ~np.isfinite(z)] = -1
    order = np.argsort(z)[::-1][:top]
    label = "optimised on even events" if validate else "all events"
    print(f"\nTop {top} windows of {var} ({label}); requirement: >= {min_raw} raw bkg MC events")
    hdr = f"{'window':<26}{'S':>10}{'B':>10}{'Z_Asimov':>10}"
    if validate:
        hdr += f"{'Z_odd':>10}"
    print(hdr)
    sname = sanitize(var)
    for k in order:
        if z[k] < 0:
            break
        a, c = ii[k], jj[k]
        parts_expr = []
        if a > 0:
            parts_expr.append(f"({sname} >= {edges[a]:.6g})")
        if c < n:
            parts_expr.append(f"({sname} < {edges[c]:.6g})")
        expr = " & ".join(parts_expr) if parts_expr else "True"
        line = f"{expr:<26}{s[k]:>10.4g}{b[k]:>10.4g}{z[k]:>10.3f}"
        if validate:
            sv = stats["valid"]["S"][c] - stats["valid"]["S"][a]
            bv = stats["valid"]["B"][c] - stats["valid"]["B"][a]
            line += f"{float(asimov_z(sv, bv)):>10.3f}"
        print(line)
    if validate:
        print("Z_odd = significance of the same window on the other half of the events: a large drop "
              "with respect to Z_Asimov means the window is tuned on MC fluctuations.")
    print("Paste the chosen window into the 'regions' of the config and run with --mode cut.")


# ----------------------------------------------------------------------------
# ranking of all the variables (per signal label) + automatic datacards + greedy cut flow
# ----------------------------------------------------------------------------
def group_masks(procs, proc_masks, group, n_events):
    """Signal = events of the processes in `group`; background = ALL the other processes."""
    sig = np.zeros(n_events, dtype=bool)
    bkg = np.zeros(n_events, dtype=bool)
    scale = np.ones(n_events)
    for p, pm in proc_masks.items():
        (sig if p in group else bkg)[pm] = True
        scale[pm] = procs[p].get("scale", 1.0)
    return sig, bkg, scale


def read_variable(trees, key):
    parts = []
    for t in trees:
        a = t[key].array(library="np")
        if a.ndim != 1 or a.dtype.kind not in "fiub":
            return None
        parts.append(a.astype(float))
    return np.concatenate(parts)


def value_range(x, ok, sig, qlo, qhi):
    """Range of the grid: quantiles of all the events, EXTENDED to the quantiles of the signal events.
    (The background dominates the statistics and is often much steeper than the signal: with the
    quantiles of all the events alone, a signal living in the far tail of the background would be
    folded into one single last bin and its discriminating power hidden.)"""
    lo, hi = np.quantile(x[ok], [qlo, qhi])
    s = ok & sig
    if int(s.sum()) >= 20:
        slo, shi = np.quantile(x[s], [qlo, qhi])
        lo, hi = min(lo, slo), max(hi, shi)
    return lo, hi


def shape_significance(idx, ok, sig, bkg, wt, edges, min_raw):
    """Binned Asimov significance of one variable: bins are merged (left to right) until every bin has
    at least min_raw raw background MC events, then the per-bin Z are summed in quadrature.
    Returns (Z, number of merged bins, merged bin edges)."""
    n = len(edges) - 1
    S = np.bincount(idx[ok & sig], weights=wt[ok & sig], minlength=n)
    B = np.bincount(idx[ok & bkg], weights=wt[ok & bkg], minlength=n)
    R = np.bincount(idx[ok & bkg], minlength=n)
    merged, ups, aS, aB, aR = [], [], 0.0, 0.0, 0
    for i in range(n):
        aS += S[i]
        aB += B[i]
        aR += R[i]
        if aR >= min_raw:
            merged.append([aS, aB])
            ups.append(edges[i + 1])
            aS, aB, aR = 0.0, 0.0, 0
    if aS > 0 or aB > 0:                       # leftover at the end: merge into the last bin
        if merged:
            merged[-1][0] += aS
            merged[-1][1] += aB
            ups[-1] = edges[n]
        else:
            merged.append([aS, aB])
            ups.append(edges[n])
    if not merged:
        return np.nan, 0, np.array([edges[0], edges[n]])
    m = np.array(merged)
    z = float(np.sqrt(np.nansum(asimov_z(m[:, 0], m[:, 1]) ** 2)))
    return z, len(merged), np.array([edges[0]] + ups)


def best_window(idx, ok, sig, bkg, wt, half, n, min_raw, validate, parts=None):
    """Best window [edge_a, edge_c) of one variable; optimised on the even events and (validate=True)
    re-evaluated on the odd ones. Windows touching the ends are open (under/overflow folded in).
    `parts` = {"train": (mask, factor), "valid": (mask, factor)} overrides the even/odd split."""
    if parts is None:
        parts = {"train": (half, 2.0), "valid": (~half, 2.0)} if validate else {"train": (np.ones_like(half), 1.0)}

    def cum(mask, weights):
        m = ok & mask
        return np.concatenate([[0.0], np.cumsum(np.bincount(idx[m], weights=weights[m], minlength=n))])

    ones = np.ones(len(wt))
    st = {k: dict(S=f * cum(sig & p, wt), B=f * cum(bkg & p, wt), R=cum(bkg & p, ones)) for k, (p, f) in parts.items()}
    ii, jj = np.triu_indices(n + 1, k=1)
    t = st["train"]
    z = asimov_z(t["S"][jj] - t["S"][ii], t["B"][jj] - t["B"][ii])
    z[((t["R"][jj] - t["R"][ii]) < min_raw) | ~np.isfinite(z)] = -1
    k = int(np.argmax(z))
    if z[k] < 0:
        return None
    a, c = int(ii[k]), int(jj[k])
    out = {"a": a, "c": c, "z_opt": float(z[k]), "z_val": np.nan}
    if "valid" in st:
        v = st["valid"]
        out["z_val"] = float(asimov_z(v["S"][c] - v["S"][a], v["B"][c] - v["B"][a]))
    return out


def window_expr(sname, edges, a, c, n):
    conds = []
    if a > 0:
        conds.append(f"({sname} >= {edges[a]:.4g})")
    if c < n:
        conds.append(f"({sname} < {edges[c]:.4g})")
    return conds


def run_rank(cfg, variables, w, procs, proc_masks, n_events, out, groups):
    """Rank all variables by shape significance and best-window significance, per signal group."""
    rk = cfg.get("rank", {})
    n = int(rk.get("nbins", 40))
    min_raw = int(rk.get("min_bkg_raw", 20))
    top = int(rk.get("top", 15))
    qlo, qhi = rk.get("quantiles", [0.005, 0.995])
    validate = bool(rk.get("validate", True))
    exclude = rk.get("exclude", [])
    cards_top = int(rk.get("cards_top", 1))
    pre = np.ones(n_events, dtype=bool)
    if cfg.get("preselection"):
        pre = np.asarray(evaluate(cfg["preselection"], variables), dtype=bool)
    half = (np.arange(n_events) % 2 == 0)

    G = {}
    for g in groups:
        sig, bkg, scale = group_masks(procs, proc_masks, g, n_events)
        G["+".join(g)] = dict(group=g, sig=sig, bkg=bkg, wt=w * scale, base=pre & (sig | bkg), rows=[])
    base = pre & np.logical_or.reduce([d["sig"] | d["bkg"] for d in G.values()])
    any_sig = np.logical_or.reduce([d["sig"] for d in G.values()])

    trees = [uproot.open(s["file"])[cfg["tree"]] for s in cfg["samples"]]
    common = set.intersection(*[set(t.keys()) for t in trees])
    if rk.get("variables"):
        wanted = {sanitize(v) for v in rk["variables"]}
        keys = sorted(k for k in common if sanitize(k) in wanted)
    else:
        skip = {cfg["kind_branch"], cfg["weight_branch"]}
        keys = sorted(k for k in common if k not in skip and not any(e in k for e in exclude))
    print(f"\nRanking {len(keys)} variables for {len(G)} signal definition(s): {list(G)}  "
          f"(n bins = {n}, min raw bkg per bin = {min_raw})")

    for key in keys:
        x = read_variable(trees, key)
        if x is None:
            continue
        ok = base & np.isfinite(x)
        if not ok.any():
            continue
        lo, hi = value_range(x, ok, any_sig, qlo, qhi)
        if not hi > lo:
            continue
        edges = np.linspace(lo, hi, n + 1)
        idx = np.digitize(np.clip(x, lo, np.nextafter(hi, -np.inf)), edges) - 1   # tails folded in
        idx = np.clip(idx, 0, n - 1)                                              # (NaN rows are excluded by ok)
        sname = sanitize(key)
        for name, d in G.items():
            sig, bkg, wt = d["sig"], d["bkg"], d["wt"]
            if int((ok & bkg).sum()) < min_raw or not (ok & sig).any():
                continue
            zs, nb, medges = shape_significance(idx, ok, sig, bkg, wt, edges, min_raw)
            bw = best_window(idx, ok, sig, bkg, wt, half, n, min_raw, validate)
            window, z_opt, z_val = "-", np.nan, np.nan
            if bw is not None:
                conds = window_expr(sname, edges, bw["a"], bw["c"], n)
                window = " & ".join(conds) if conds else "True"
                z_opt, z_val = bw["z_opt"], bw["z_val"]
            sig_tot = float(wt[pre & sig].sum())
            d["rows"].append(dict(variable=key, lo=lo, hi=hi, z_shape=zs, nbins=nb, z_cut_opt=z_opt, z_cut_odd=z_val,
                                  window=window, medges=medges,
                                  sig_ok=float(wt[ok & sig].sum() / sig_tot) if sig_tot > 0 else np.nan))

    for name, d in G.items():
        d["rows"].sort(key=lambda r: -np.nan_to_num(r["z_shape"], nan=-1.0))

    # ---- print + csv
    for name, d in G.items():
        z0 = float(asimov_z(d["wt"][d["base"] & d["sig"]].sum(), d["wt"][d["base"] & d["bkg"]].sum()))
        print(f"\n=== signal = {name}  (background = all the other labels) | "
              f"no-cut baseline: S = {d['wt'][d['base'] & d['sig']].sum():.4g}, B = {d['wt'][d['base'] & d['bkg']].sum():.4g}, "
              f"Z_Asimov = {z0:.3f} ===")
        print(f"{'#':>3} {'variable':<28}{'Z_shape':>9}{'bins':>6}{'Z_cut':>9}"
              f"{'Z_cut_odd' if validate else '':>11}{'sig_ok':>8}  window")
        for i, r in enumerate(d["rows"][:top], 1):
            print(f"{i:>3} {r['variable']:<28}{r['z_shape']:>9.3f}{r['nbins']:>6d}{r['z_cut_opt']:>9.3f}"
                  f"{(r['z_cut_odd'] if validate else float('nan')):>11.3f}{r['sig_ok']:>8.2f}  {r['window']}")
    print("\nA variable is useful only if Z_shape is clearly ABOVE the no-cut baseline of its block: a variable "
          "with no discriminating power gives Z_shape ~ baseline (not zero).")
    print("Z_shape  = Asimov significance using ALL the bins of the variable (bins merged until each has "
          f">= {min_raw} raw bkg MC events).\nZ_cut    = best single window, optimised on the even events"
          + ("; Z_cut_odd = the same window on the odd events (the honest number)." if validate else ".")
          + "\nsig_ok   = fraction of the signal yield for which the variable is defined (not NaN).")
    out = Path(out)
    with open(out / "rank_variables.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["signal", "rank", "variable", "range_lo", "range_hi", "z_shape", "bins_after_merge",
                     "z_cut_opt", "z_cut_odd", "sig_ok", "window"])
        for name, d in G.items():
            for i, r in enumerate(d["rows"], 1):
                wr.writerow([name, i, r["variable"], f"{r['lo']:.6g}", f"{r['hi']:.6g}", f"{r['z_shape']:.6g}",
                             r["nbins"], f"{r['z_cut_opt']:.6g}", f"{r['z_cut_odd']:.6g}", f"{r['sig_ok']:.4g}",
                             r["window"]])
    print(f"\nFull table in {out / 'rank_variables.csv'}")

    # ---- automatic datacards for the best variable(s) of every signal
    if cards_top > 0:
        print(f"\nDatacards for the best {cards_top} variable(s) of every signal "
              f"(binning = the merged bins used for Z_shape):")
        for name, d in G.items():
            for r in d["rows"][:cards_top]:
                x = read_variable(trees, r["variable"])
                sname = sanitize(r["variable"])
                cfg2 = dict(cfg)
                cfg2["mode"] = "bins"
                cfg2["bins"] = {"variable": sname, "edges": [float(e) for e in r["medges"]], "overflow": True}
                v2 = dict(variables)
                v2[sname] = x
                sub = out / sanitize(name) / sname
                rows2 = produce_cards(cfg2, v2, w, procs, d["group"], proc_masks, n_events, sub, verbose=False)
                zt = np.sqrt(np.nansum([r2[5] ** 2 for r2 in rows2]))
                print(f"  {name:<10} {r['variable']:<26} -> {sub}/   (Z_Asimov of the card = {zt:.3f})")

    # ---- greedy cut flow + iterative refinement; 3-way split: optimise (50%) / validate (25%) / test (25%)
    cf = cfg.get("cutflow")
    if not cf:
        return
    steps_max = int(cf.get("max_steps", 4))
    min_gain = float(cf.get("min_gain", 0.05))
    ncand = int(cf.get("candidates", 12))
    refine = bool(cf.get("refine", True))
    refine_iters = int(cf.get("refine_iters", 5))
    tol = float(cf.get("refine_tol", 1e-3))
    split = np.arange(n_events) % 4
    P_opt, P_val, P_test = split < 2, split == 2, split == 3
    parts = {"train": (P_opt, 2.0), "valid": (P_val, 4.0)}
    X = {}
    for d in G.values():
        for r in d["rows"][:ncand]:
            if r["variable"] not in X:
                X[r["variable"]] = read_variable(trees, r["variable"])

    def cut_mask(m, x, lo, hi):
        m = m.copy()
        if lo is not None:
            m &= (x >= lo)
        if hi is not None:
            m &= (x < hi)
        return m

    def cut_expr(key, lo, hi):
        sname = sanitize(key)
        return " & ".join(([f"({sname} >= {lo:g})"] if lo is not None else [])
                          + ([f"({sname} < {hi:g})"] if hi is not None else []))

    def simplify(steps_in):
        """cuts on the same variable -> one window (intersection); the selection does not change"""
        merged, order = {}, []
        for st in steps_in:
            k = st["key"]
            if k not in merged:
                merged[k] = [st["lo"], st["hi"]]
                order.append(k)
            else:
                lo, hi = merged[k]
                merged[k] = [max([v for v in (lo, st["lo"]) if v is not None], default=None),
                             min([v for v in (hi, st["hi"]) if v is not None], default=None)]
        return [dict(key=k, lo=merged[k][0], hi=merged[k][1]) for k in order]

    result = {}
    print(f"\n=== Cut flow: greedy (max {steps_max} cuts; a cut is kept only if Z on the VALIDATION events grows by "
          f"more than {min_gain:.0%})" + (f" + iterative refinement (max {refine_iters} rounds)" if refine else "")
          + " ===\nEvents are split in optimisation 50% / validation 25% / test 25%: the TEST events never "
            "enter any decision, Z_test is the number to quote.")
    for name, d in G.items():
        sig, bkg, wt = d["sig"], d["bkg"], d["wt"]

        def zpart(m, part, f):
            return float(asimov_z(f * wt[m & sig & part].sum(), f * wt[m & bkg & part].sum()))

        def best_in(m, key):
            """best window of variable `key` inside the selection m, optimised on the optimisation events"""
            x = X[key]
            okk = m & np.isfinite(x)
            if int((okk & bkg).sum()) < 2 * min_raw or not (okk & sig).any():
                return None
            lo_q, hi_q = value_range(x, okk, sig, qlo, qhi)
            if not hi_q > lo_q:
                return None
            edges = np.linspace(lo_q, hi_q, n + 1)
            idx = np.clip(np.digitize(np.clip(x, lo_q, np.nextafter(hi_q, -np.inf)), edges) - 1, 0, n - 1)
            bw = best_window(idx, okk, sig, bkg, wt, None, n, min_raw, True, parts)
            if bw is None:
                return None
            lo = float(f"{edges[bw['a']]:.6g}") if bw["a"] > 0 else None
            hi = float(f"{edges[bw['c']]:.6g}") if bw["c"] < n else None
            return bw, lo, hi

        steps = []

        def selection(skip=None):
            m = d["base"].copy()
            for j, st in enumerate(steps):
                if j != skip:
                    m = cut_mask(m, X[st["key"]], st["lo"], st["hi"])
            return m

        def zs(m):
            return zpart(m, P_opt, 2.0), zpart(m, P_val, 4.0), zpart(m, P_test, 4.0)

        z0 = zs(d["base"])
        cur = z0[1]
        print(f"\n[{name}] no cuts:  Z_opt = {z0[0]:.3f}   Z_val = {z0[1]:.3f}   Z_test = {z0[2]:.3f}")
        for _ in range(steps_max):
            m = selection()
            best = None
            for r in d["rows"][:ncand]:
                res = best_in(m, r["variable"])
                if res is None or (res[1] is None and res[2] is None):
                    continue
                if best is None or res[0]["z_opt"] > best[0]["z_opt"]:
                    best = (res[0], r["variable"], res[1], res[2])
            if best is None:
                break
            bw, key, lo, hi = best
            if not (bw["z_val"] > cur * (1 + min_gain)):
                print(f"  stop: the best candidate ({key}) gives Z_val = {bw['z_val']:.3f}, "
                      f"not above {cur:.3f} by {min_gain:.0%}")
                break
            steps.append(dict(key=key, lo=lo, hi=hi))
            cur = zpart(selection(), P_val, 4.0)
            print(f"  cut {len(steps)}: {cut_expr(key, lo, hi):<46} Z_opt = {bw['z_opt']:.3f}   Z_val = {cur:.3f}"
                  f"   (Z_test = {zpart(selection(), P_test, 4.0):.3f}, info only)")
            m_now = selection()
            print(f"         after the cut: S = {wt[m_now & sig].sum():.4g}  B = {wt[m_now & bkg].sum():.4g}  "
                  f"| raw MC events: signal {int((m_now & sig).sum())}, background {int((m_now & bkg).sum())}")
        if not steps:
            result[name] = {"expression": "", "steps": []}
            print("  no cut passed the validation: nothing to apply for this signal.")
            continue
        steps[:] = simplify(steps)
        zg = zs(selection())
        greedy_steps = [dict(st) for st in steps]

        if refine:
            for it in range(refine_iters):
                changed = False
                k = 0
                while k < len(steps):
                    st = steps[k]
                    m = selection(skip=k)
                    z_cur = zpart(cut_mask(m, X[st["key"]], st["lo"], st["hi"]), P_val, 4.0)
                    res = best_in(m, st["key"])
                    if res is None or (res[1], res[2]) == (st["lo"], st["hi"]):
                        k += 1
                        continue
                    bw, lo, hi = res
                    z_new = zpart(cut_mask(m, X[st["key"]], lo, hi), P_val, 4.0)
                    if lo is None and hi is None:          # best window = no cut at all: drop it if not worse
                        if z_new >= z_cur:
                            print(f"  refine {it + 1}: cut on {st['key']} dropped (Z_val {z_cur:.3f} -> {z_new:.3f})")
                            del steps[k]
                            changed = True
                            continue
                    elif z_new > z_cur * (1 + tol):
                        print(f"  refine {it + 1}: {cut_expr(st['key'], st['lo'], st['hi'])}  ->  "
                              f"{cut_expr(st['key'], lo, hi)}   (Z_val {z_cur:.3f} -> {z_new:.3f})")
                        steps[k] = dict(key=st["key"], lo=lo, hi=hi)
                        changed = True
                    k += 1
                if not changed:
                    break

        steps[:] = simplify(steps)
        zf = zs(selection())
        m_fin = selection()
        print(f"  final selection: S = {wt[m_fin & sig].sum():.4g}  B = {wt[m_fin & bkg].sum():.4g}  "
              f"| raw MC events: signal {int((m_fin & sig).sum())}, background {int((m_fin & bkg).sum())}")
        expr = " & ".join(cut_expr(st["key"], st["lo"], st["hi"]) for st in steps)
        print(f"  greedy : Z_opt = {zg[0]:.3f}   Z_val = {zg[1]:.3f}   Z_test = {zg[2]:.3f}")
        if refine:
            print(f"  refined: Z_opt = {zf[0]:.3f}   Z_val = {zf[1]:.3f}   Z_test = {zf[2]:.3f}"
                  f"   ({'changed' if steps != greedy_steps else 'same as greedy'})")
        print(f"  selection: {expr if expr else '(none)'}")
        result[name] = {"expression": expr, "steps": steps, "greedy_steps": greedy_steps,
                        "z_greedy": {"opt": zg[0], "val": zg[1], "test": zg[2]},
                        "z_final": {"opt": zf[0], "val": zf[1], "test": zf[2]}, "z_nocut": {"opt": z0[0], "val": z0[1], "test": z0[2]}}
        if expr and cf.get("cards", True):
            cfg2 = dict(cfg)
            cfg2["mode"] = "cut"
            cfg2["regions"] = {"SR": expr}
            cfg2["per_region_cards"] = False
            v2 = dict(variables)
            for st in steps:
                v2[sanitize(st["key"])] = X[st["key"]]
            sub = out / sanitize(name) / "cutflow"
            produce_cards(cfg2, v2, w, procs, d["group"], proc_masks, n_events, sub, verbose=False)
            print(f"  cut-and-count card (all events) in {sub}/")
    (out / "cutflow.json").write_text(json.dumps(result, indent=2))
    print("\nTo look at the SHAPE of another variable after these cuts: put the selection in 'preselection' "
          "(it is combined with '&' to any existing one) and run --mode rank again. See cutflow.json.\n"
          "Z_test uses 25% of the events (rescaled to the full luminosity): it is statistically noisy but unbiased.")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("--mode", choices=["bins", "cut", "scan", "rank"])
    ap.add_argument("--format", choices=["counting", "shapes"])
    ap.add_argument("--signal", nargs="+", help="processes treated as signal (others become background)")
    ap.add_argument("--lumi", type=float, help="integrated luminosity in pb^-1")
    ap.add_argument("--outdir")
    args = ap.parse_args()

    cfg = json.load(open(args.config))
    cfg.setdefault("tree", "Events")
    cfg.setdefault("kind_branch", "kind_events")
    cfg.setdefault("weight_branch", "Weight_weight")
    cfg.setdefault("systematics", [])
    cfg.setdefault("mc_stat", True)
    cfg.setdefault("min_raw_warn", 10)
    cfg.setdefault("format", "counting")
    cfg.setdefault("outdir", "datacards_out")
    if args.mode:
        cfg["mode"] = args.mode
    if args.format:
        cfg["format"] = args.format
    if args.lumi:
        cfg["lumi_pb"] = args.lumi
    if args.outdir:
        cfg["outdir"] = args.outdir
    if cfg.get("mode") not in ("bins", "cut", "scan", "rank"):
        sys.exit(f"ERROR: invalid 'mode': {cfg.get('mode')!r} (use bins, cut, scan or rank)")
    if cfg["format"] not in ("counting", "shapes"):
        sys.exit(f"ERROR: invalid 'format': {cfg['format']!r} (use 'counting' or 'shapes', plural)")
    procs = cfg["processes"]
    for p in procs:
        if not re.fullmatch(r"\w+", p):
            sys.exit(f"ERROR: process name '{p}' must contain only letters, digits and underscores")
    signals = args.signal if args.signal else [p for p in procs if procs[p].get("signal")]
    unknown = [p for p in signals if p not in procs]
    if unknown or not signals:
        sys.exit(f"ERROR: invalid signal list {signals} (processes: {list(procs)})")
    mode = cfg["mode"]
    print(f"mode = {mode} | lumi = {cfg['lumi_pb']:.6g} pb^-1 | signal = {signals} | "
          f"background = {[p for p in procs if p not in signals]}")

    exprs = [cfg.get("preselection", "")]
    if mode == "bins":
        exprs.append(cfg["bins"]["variable"])
    elif mode == "cut":
        exprs += list(cfg["regions"].values())
    elif mode == "scan":
        exprs.append(cfg["scan"]["variable"])
    print("Reading samples:")
    kind, w, variables = load_data(cfg, tokens_of(exprs))
    n_events = len(kind)

    proc_masks = {p: np.isin(kind, procs[p]["codes"]) for p in procs}
    used = np.zeros(n_events, dtype=bool)
    for m in proc_masks.values():
        used |= m
    if (~used).any():
        print(f"NOTE: {int((~used).sum())} events have a kind code not assigned to any process "
              f"(codes: {sorted(set(np.unique(kind[~used]).tolist()))}) and are ignored.")

    if mode == "rank":
        out = Path(cfg["outdir"])
        out.mkdir(parents=True, exist_ok=True)
        if cfg.get("rank", {}).get("per_signal", True) and not args.signal:
            groups = [[p] for p in procs if procs[p].get("signal")]      # one analysis per signal label
        else:
            groups = [signals]                                           # signals treated together
        run_rank(cfg, variables, w, procs, proc_masks, n_events, out, groups)
        return

    if mode == "scan":
        run_scan(cfg, variables, kind, w, procs, signals, proc_masks, n_events)
        return

    produce_cards(cfg, variables, w, procs, signals, proc_masks, n_events, Path(cfg["outdir"]))


if __name__ == "__main__":
    main()
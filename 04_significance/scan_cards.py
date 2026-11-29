#!/usr/bin/env python3
r"""
Expected significance versus integrated luminosity for any set of counting datacards,
e.g. the kinematic analyses of kinematic/ (one variable at a time, cut-and-count with
optimised cuts) or the NN region cards of one dataset.

Analyses are given either explicitly (``--analyses``: card files or directories,
whose cards are combined) or discovered in a results tree of run_kinematic_all.py
(``--results``: every directory containing ``datacard_combined.txt``, labelled
<dataset>/<signal>/<analysis>); in the latter case an overlay plot compares, for
every (dataset, signal), all its analyses.

The yields of the cards must correspond to the nominal luminosity of
significance_config.json; ``--reweightings`` repeats the scans with rescaled
signal/background yields.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from significance_lib import Engine, merge_cards
from significance_plots import Scanner, curve_rows, load_settings, plot_overlay, plot_standard, summary_row, write_csv


def cards_of(path: Path, pattern: str) -> list[tuple[str, str]]:
    if path.is_file():
        return [(path.stem.replace("datacard_", ""), str(path))]
    found = sorted(path.glob(pattern)) or sorted(path.glob("datacard_*.txt"))
    return [(f.stem.replace("datacard_", ""), str(f)) for f in found]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--analyses", nargs="+", help="card files or directories (one analysis each)")
    src.add_argument("--results", help="results tree of run_kinematic_all.py")
    ap.add_argument("--labels", nargs="+", default=None, help="labels of --analyses")
    ap.add_argument("--card-glob", default="datacard_combined.txt",
                    help="cards used inside a directory (fallback: all datacard_*.txt, combined)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--config", default=None, help="settings (default: significance_config.json)")
    ap.add_argument("--reweightings", nargs="+", default=["fl"], help="re-weightings of the config")
    ap.add_argument("--overlay", default=None, help="title of an extra plot with all the --analyses together")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--no-stat-curve", action="store_true")
    ap.add_argument("--no-fallback", action="store_true")
    ap.add_argument("--replica-only", action="store_true")
    args = ap.parse_args()

    settings = load_settings(args.config)
    out = Path(args.out)
    engine = Engine(out / "_cache" / "points.json", use_combine=not args.replica_only, fallback=not args.no_fallback)
    scanner = Scanner(settings, engine, args.jobs, not args.no_stat_curve)

    analyses: list[tuple[str, tuple, list]] = []            # (label, group, cards)
    if args.results:
        root = Path(args.results)
        for card in sorted(root.rglob("datacard_combined.txt")):
            rel = card.parent.relative_to(root)
            group = rel.parts[:-1] if len(rel.parts) > 1 else ("all",)
            analyses.append(("/".join(rel.parts), group, [(rel.parts[-1], str(card))]))
    else:
        labels = args.labels or [Path(a).stem if Path(a).is_file() else Path(a).name for a in args.analyses]
        if len(labels) != len(args.analyses):
            raise SystemExit("--labels must have one entry per analysis")
        for lab, a in zip(labels, args.analyses):
            analyses.append((lab, ("overlay",), cards_of(Path(a), args.card_glob)))
    analyses = [a for a in analyses if a[2]]
    if not analyses:
        raise SystemExit("no datacard found")

    summary, curves = [], []
    for rw_name in args.reweightings:
        rw = settings["reweightings"][rw_name]
        suffix = f" ({rw['title']})" if rw.get("title") else ""
        groups: dict[tuple, dict] = {}
        for label, group, pairs in analyses:
            safe = label.replace("/", "__").replace(" ", "_")
            card = merge_cards(pairs, out / "_cache" / "cards" / safe / "combined.txt", engine.use_combine)
            print(f"[{rw_name}] {label}: {len(pairs)} card(s)", flush=True)
            r = scanner.analyse(card, rw)
            plot_standard(out / rw_name / f"significance_{safe}.png", f"{label}{suffix}", r, settings)
            summary.append(summary_row(r, reweighting=rw_name, analysis=label))
            curves += curve_rows(settings, r, reweighting=rw_name, analysis=label)
            groups.setdefault(group, {})[label.split("/")[-1] if args.results else label] = r["comb"]
            print(f"   Z({settings['luminosity_nominal_ab']} ab^-1): Combine {r['zc'][0]:.4g} [{r['zc'][1]}], "
                  f"Asimov {r['z_asimov']:.4g}")
        for group, named in groups.items():
            if args.results and len(named) > 1:
                plot_overlay(out / rw_name / "overlay" / f"significance_{'__'.join(group)}.png",
                             f"{' / '.join(group)}{suffix}", named, settings)
            elif not args.results and args.overlay:
                plot_overlay(out / rw_name / "overlay.png", f"{args.overlay}{suffix}", named, settings)

    write_csv(out / "summary.csv", summary)
    write_csv(out / "curves.csv", curves)
    scanner.close()
    print(f"\nDone: {out / 'summary.csv'}")


if __name__ == "__main__":
    main()

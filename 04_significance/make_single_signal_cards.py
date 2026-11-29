#!/usr/bin/env python3
"""
One-signal-at-a-time datacards from the NN region datacards.

The region cards written by 03_nn_classification/make_datacards.py treat every VBS
process as signal (id <= 0): their significance is "any VBS versus background".
To study ONE process at a time, that process gets id 0 and all the others (the
other VBS processes and the background) positive ids, i.e. they become background.
All the regions are kept, since the chosen process is present in all of them.

    <datacards>/datacard_<region>.txt  ->  <out>/<signal>/datacard_<region>.txt
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def is_int(x: str) -> bool:
    return re.fullmatch(r"-?\d+", x) is not None


def process_names(path: Path) -> list[str]:
    names = []
    for line in path.read_text().splitlines():
        t = line.split()
        if t and t[0] == "process" and not all(is_int(x) for x in t[1:]):
            names += t[1:]
    return list(dict.fromkeys(names))


def rewrite_card(path: Path, signal: str, keep_mcstats: bool) -> str:
    out, names = [], []
    for line in path.read_text().splitlines():
        t = line.split()
        if t and t[0] == "process":
            if not all(is_int(x) for x in t[1:]):          # process names
                names = t[1:]
                out.append(line)
            else:                                          # process ids: signal -> 0, everything else -> 1, 2, ...
                ids, k = {}, 1
                for n in dict.fromkeys(names):
                    ids[n] = 0 if n == signal else k
                    k += n != signal
                out.append("process      " + "".join(f"{ids[n]:>14d}" for n in names))
            continue
        if not keep_mcstats and len(t) >= 2 and t[1] == "autoMCStats":
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datacards", required=True, help="directory with the region cards datacard_<region>.txt")
    ap.add_argument("--out", required=True, help="output directory (one sub-directory per signal)")
    ap.add_argument("--background", default="bkg", help="name of the true background process")
    ap.add_argument("--keep-mcstats", action="store_true", help="keep the autoMCStats lines (default: removed)")
    args = ap.parse_args()

    cards = sorted(Path(args.datacards).glob("datacard_*.txt"))
    if not cards:
        raise SystemExit(f"no datacard_*.txt in {args.datacards}")
    signals = list(dict.fromkeys(n for c in cards for n in process_names(c) if n != args.background))
    print(f"cards: {[c.name for c in cards]}\nsignals: {signals}")
    for sig in signals:
        d = Path(args.out) / sig
        d.mkdir(parents=True, exist_ok=True)
        for c in cards:
            (d / c.name).write_text(rewrite_card(c, sig, args.keep_mcstats))
        print(f"  {sig:8s} -> {d}/ ({len(cards)} cards)")


if __name__ == "__main__":
    main()

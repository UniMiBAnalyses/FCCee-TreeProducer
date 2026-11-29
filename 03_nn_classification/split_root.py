#!/usr/bin/env python3
"""
Split a ROOT tree into two (or more) files with consecutive event ranges.

Only uproot is needed.
"""
from __future__ import annotations

import argparse

import numpy as np
import uproot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="input ROOT file")
    ap.add_argument("--tree", default="Events", help="tree name")
    ap.add_argument("--parts", type=int, default=2, help="number of output files")
    ap.add_argument("--prefix", default="split", help="output files <prefix>_<i>.root")
    ap.add_argument("--chunk-size", type=int, default=250000)
    args = ap.parse_args()

    with uproot.open(args.input) as f:
        tree = f[args.tree]
        n = tree.num_entries
        edges = np.linspace(0, n, args.parts + 1).astype(int)
        print(f"{n} events -> {args.parts} files")
        for i in range(args.parts):
            name = f"{args.prefix}_{i + 1}.root"
            with uproot.recreate(name) as out:
                first = True
                for chunk in tree.iterate(library="ak", entry_start=edges[i], entry_stop=edges[i + 1],
                                          step_size=args.chunk_size):
                    data = {f: chunk[f] for f in chunk.fields}
                    # counters of jagged branches ("n<branch>") are recreated by uproot itself
                    jagged = {f for f, v in data.items() if v.ndim > 1}
                    data = {f: v for f, v in data.items() if not (f.startswith("n") and f[1:] in jagged)}
                    if first:                                   # TTree with the same branch types
                        out.mktree(args.tree, {f: v.type.content for f, v in data.items()})
                        first = False
                    out[args.tree].extend(data)
            print(f"  {name}: {edges[i + 1] - edges[i]} events")


if __name__ == "__main__":
    main()

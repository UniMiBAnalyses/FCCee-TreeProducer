#!/usr/bin/env python3
r"""
Convert all the LHE files of a directory with lhe2root.py (in parallel) and merge them.

    <lhe-dir>/events_*.lhe(.gz)  ->  <root-dir>/<prefix>_<i>.root  ->  <output> (merged)

The merge uses ROOT's ``hadd`` if available, otherwise uproot.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import awkward as ak
import uproot

from lhe2root import convert


def file_index(path: Path) -> str:
    """'events_12.lhe.gz' -> '12' (the file stem if no number is found)."""
    m = re.search(r"(\d+)", path.name)
    return m.group(1) if m else path.name.split(".")[0]


def convert_one(lhe: Path, out: Path, z_window: float | None):
    try:
        convert(str(lhe), str(out), z_window, verbose=False)
        return lhe.name, out.name, None
    except Exception as e:                       
        return lhe.name, out.name, f"{type(e).__name__}: {e}"


def merge(files: list[Path], output: Path, tree: str = "Events") -> None:
    if shutil.which("hadd"):
        subprocess.run(["hadd", "-f", str(output), *map(str, files)], check=True)
        return
    print("hadd not found: merging with uproot")
    with uproot.recreate(output) as out:
        for i, path in enumerate(files):
            with uproot.open(path) as f:
                data = f[tree].arrays(library="ak")
            # counters of jagged branches (nLHEPart) are recreated by uproot
            cols = {k: data[k] for k in data.fields if not (k.startswith("n") and k[1:] in data.fields)}
            jagged = {k[:-len("_pt")] for k in cols if k.endswith("_pt") and cols[k].ndim > 1}
            groups = {g: ak.zip({k[len(g) + 1:]: cols.pop(k) for k in list(cols) if k.startswith(g + "_")})
                      for g in jagged}
            cols.update(groups)
            if i == 0:
                out.mktree(tree, {k: ak.type(v) for k, v in cols.items()})
            out[tree].extend(cols)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lhe-dir", required=True, help="directory with the LHE files")
    ap.add_argument("--pattern", default="events_*.lhe*", help="LHE file pattern (default: events_*.lhe*)")
    ap.add_argument("--root-dir", required=True, help="directory of the converted files")
    ap.add_argument("--prefix", default="events", help="converted files: <prefix>_<i>.root")
    ap.add_argument("--output", required=True, help="merged ROOT file")
    ap.add_argument("--z-window", type=float, default=None, help="passed to lhe2root (ZZ / ZZ+H Z-mass window)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--no-merge", action="store_true", help="only convert")
    args = ap.parse_args()

    lhe_files = sorted(Path(args.lhe_dir).glob(args.pattern))
    if not lhe_files:
        sys.exit(f"no '{args.pattern}' file in {args.lhe_dir}")
    root_dir = Path(args.root_dir)
    root_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(lhe_files)} LHE files, {args.workers} parallel conversions")

    outputs, failed = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(convert_one, f, root_dir / f"{args.prefix}_{file_index(f)}.root", args.z_window)
                for f in lhe_files]
        for job in as_completed(jobs):
            lhe, root, err = job.result()
            if err:
                failed.append((lhe, err))
                print(f"  [FAILED] {lhe}: {err}")
            else:
                outputs.append(root_dir / root)
                print(f"  [OK] {lhe} -> {root}")
    print(f"{len(outputs)}/{len(lhe_files)} files converted")
    if failed:
        sys.exit("some conversions failed: nothing merged")
    if args.no_merge:
        return

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    merge(sorted(outputs), output)
    print(f"merged file: {output}")


if __name__ == "__main__":
    main()

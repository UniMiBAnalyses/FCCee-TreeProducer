#!/usr/bin/env python3
r"""
Cross-section scan versus centre-of-mass energy with MadGraph5_aMC@NLO.

For every sqrt(s) point the script launches ``bin/generate_events`` of an
already generated MG5 process directory, sets the beam energy and the number of
events, and reads the integrated cross section (and its MC error) from the
results page of that run. The scan is written to a CSV file with columns

    sqrt_s_GeV, cross_section_pb, error_pb, special_label

``special_label`` is empty for the regular grid and contains the name of the
working point (e.g. ``Z+H``) for the special FCC-ee energies, which the plotting
scripts draw with dedicated markers.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_SPECIAL_POINTS = {
    "Z": 91.188,          
    "2W": 2 * 80.419,     
    "T": 173.0,           # (not an FCC-ee run)
    "Z+H": 240.0,        
    "2T": 346.0,          
}

XSEC_PATTERN = re.compile(r"s=\s*([0-9.eE+-]+)\s*&#177\s*([0-9.eE+-]+)\s*\(pb\)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--process-dir", required=True, help="MG5 process directory (output of 'output <dir>')")
    p.add_argument("--emin", type=float, default=158.0, help="first sqrt(s) of the grid [GeV]")
    p.add_argument("--emax", type=float, default=365.0, help="last sqrt(s) of the grid [GeV]")
    p.add_argument("--step", type=float, default=1.0, help="grid step [GeV]")
    p.add_argument("--nevents", type=int, default=10000, help="events generated at each point")
    p.add_argument("--special-points", default=None,
                   help="JSON file {label: sqrt_s_GeV} replacing the default FCC-ee working points; "
                        "use an empty JSON object to disable them")
    p.add_argument("--run-prefix", default="scan", help="prefix of the MG5 run names")
    p.add_argument("--output", default="cross_section_scan.csv", help="output CSV file")
    p.add_argument("--dry-run", action="store_true", help="print the energy points and exit")
    return p.parse_args()


def energy_grid(emin: float, emax: float, step: float) -> list[float]:
    n = int(round((emax - emin) / step))
    return [round(emin + i * step, 6) for i in range(n + 1)]


def run_point(process_dir: Path, run_name: str, sqrt_s: float, nevents: int) -> None:
    """Run MG5 in batch mode at a given sqrt(s): no shower/detector, symmetric beams."""
    answers = (
        "0\n"                                  
        f"set ebeam {sqrt_s / 2.0}\n"          
        f"set nevents {nevents}\n"
        "0\n"                                  
    )
    subprocess.run(
        [str(process_dir / "bin" / "generate_events"), run_name],
        cwd=process_dir, input=answers, text=True, check=False,
    )


def read_cross_section(process_dir: Path, run_name: str) -> tuple[float, float]:
    """Cross section and error in pb from HTML/<run>/results.html (0, 0 if missing)."""
    html = process_dir / "HTML" / run_name / "results.html"
    if not html.exists():
        print(f"  [warn] {html} not found -> sigma = 0")
        return 0.0, 0.0
    match = XSEC_PATTERN.search(html.read_text(errors="ignore"))
    if match is None:
        print(f"  [warn] cross section not found in {html} -> sigma = 0")
        return 0.0, 0.0
    return float(match.group(1)), float(match.group(2))


def main() -> None:
    args = parse_args()
    process_dir = Path(args.process_dir).resolve()
    if not (process_dir / "bin" / "generate_events").exists():
        sys.exit(f"{process_dir} does not look like an MG5 process directory")

    special = DEFAULT_SPECIAL_POINTS
    if args.special_points:
        special = {k: float(v) for k, v in json.loads(Path(args.special_points).read_text()).items()}

    points = [(e, label) for label, e in special.items()]
    points += [(e, "") for e in energy_grid(args.emin, args.emax, args.step)]

    if args.dry_run:
        for e, label in points:
            print(f"{e:10.3f} GeV {label}")
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sqrt_s_GeV", "cross_section_pb", "error_pb", "special_label"])
        for i, (sqrt_s, label) in enumerate(points):
            run_name = f"{args.run_prefix}_{i:03d}_{sqrt_s:g}GeV".replace(".", "p")
            tag = f" ({label})" if label else ""
            print(f"\n[{i + 1}/{len(points)}] sqrt(s) = {sqrt_s:.3f} GeV{tag}  -> run {run_name}")
            run_point(process_dir, run_name, sqrt_s, args.nevents)
            sigma, error = read_cross_section(process_dir, run_name)
            print(f"  sigma = {sigma:.6g} +- {error:.3g} pb")
            writer.writerow([sqrt_s, sigma, error, label])
            f.flush()                          # keep partial results if the scan is interrupted

    print(f"\nScan written to {out_path}")


if __name__ == "__main__":
    main()

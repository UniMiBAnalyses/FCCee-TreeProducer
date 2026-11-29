"""Helpers shared by the cross-section plotting scripts."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

PB_TO_AB = 1.0e6

# Integrated luminosity of the FCC-ee runs [ab^-1], used for the expected event counts.
FCCEE_LUMI_AB = [          
    (125.0, 205.0),        
    (200.0, 19.2),         
    (300.0, 10.8),         
    (float("inf"), 3.12),  
]

# Special points drawn by the plots: label -> (legend text, colour, marker).
SPECIAL_STYLE = {
    "2W": (r"$\sqrt{s}=WW$", "#990000", "o"),
    "Z+H": (r"$\sqrt{s}=ZH$", "#cc0000", "^"),
    "2T": (r"$\sqrt{s}=t\bar t$", "#ff0000", "s"),
}


def fccee_lumi(sqrt_s: float) -> float:
    """FCC-ee integrated luminosity [ab^-1] of the run closest to sqrt(s)."""
    for edge, lumi in FCCEE_LUMI_AB:
        if sqrt_s < edge:
            return lumi
    return FCCEE_LUMI_AB[-1][1]


@dataclass
class XsecScan:
    """Content of one scan CSV, split into the regular grid and the special points."""
    name: str
    energy: list[float] = field(default_factory=list)
    sigma: list[float] = field(default_factory=list)          # pb
    error: list[float] = field(default_factory=list)          # pb
    special_energy: list[float] = field(default_factory=list)
    special_sigma: list[float] = field(default_factory=list)
    special_error: list[float] = field(default_factory=list)
    special_label: list[str] = field(default_factory=list)


def read_scan(path: str | Path, xmin: float | None = None, xmax: float | None = None,
              exclude_labels: tuple[str, ...] = ()) -> XsecScan:
    """Read a CSV written by xsec_scan.py; the regular grid is returned sorted in energy."""
    scan = XsecScan(name=Path(path).stem)
    grid = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            e = float(row["sqrt_s_GeV"])
            s = float(row["cross_section_pb"])
            err = float(row["error_pb"])
            label = (row.get("special_label") or "").strip()
            if label in exclude_labels:
                continue
            if (xmin is not None and e < xmin) or (xmax is not None and e > xmax):
                continue
            if label:
                scan.special_energy.append(e)
                scan.special_sigma.append(s)
                scan.special_error.append(err)
                scan.special_label.append(label)
            else:
                grid.append((e, s, err))
    grid.sort()
    if grid:
        scan.energy, scan.sigma, scan.error = (list(v) for v in zip(*grid))
    return scan


def load_process_labels(path: str | Path | None = None) -> dict[str, str]:
    path = Path(path) if path else Path(__file__).with_name("processes.json")
    if not path.exists():
        return {}
    return {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("_")}


def unique_path(path: Path) -> Path:
    """path, or path_1, path_2, ... if it already exists (never overwrite a plot)."""
    candidate, i = path, 1
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}_{i}{path.suffix}")
        i += 1
    return candidate

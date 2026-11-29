"""Helpers shared by the kinematic plotting scripts (sample loading, process labels, binning)."""
from __future__ import annotations

import fnmatch
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import uproot

# the CMS-style font has no glyph for the big radical of \sqrt{s}: matplotlib falls back to a
# smaller one and logs a harmless warning for every plot
logging.getLogger("matplotlib.mathtext").setLevel(logging.ERROR)

HERE = Path(__file__).resolve().parent
LABEL_BRANCH, WEIGHT_BRANCH = "kind_events", "Weight_weight"

SAMPLE_TITLES = {
    "pair2lep": "2 charged leptons", "pair4lep": "4 charged leptons - higher-pT pair",
    "pair4lep_other": "4 charged leptons - lower-pT pair", "reco4lep": "4 charged leptons",
    "pair6lep": "6 charged leptons - pair closest to the Z", "reco6lep": "6 charged leptons",
    "allpairs6lep": "6 charged leptons - all pairs", "reco6lep_allpairs": "6 charged leptons",
}


def load_json(path: str | Path | None, default: str) -> dict:
    p = Path(path) if path else HERE / default
    return {k: v for k, v in json.loads(p.read_text()).items() if not k.startswith("_")}


@dataclass
class Processes:
    """Process codes -> name / colour, drawing order and code merging."""
    names: dict[int, str]
    colors: dict[int, str]
    order: list[int]

    @classmethod
    def load(cls, path=None) -> "Processes":
        cfg = load_json(path, "processes.json")
        procs = {int(k): v for k, v in cfg["processes"].items()}
        return cls({k: v["name"] for k, v in procs.items()}, {k: v.get("color") for k, v in procs.items()},
                   [int(c) for c in cfg.get("order", procs)])

    @staticmethod
    def merge_map(path, presets: list[str], pairs: list[str]) -> dict[int, int]:
        """--merge-preset names and --merge 'from:to' pairs -> {code: code drawn as}."""
        available = load_json(path, "processes.json").get("merge_presets", {})
        out = {}
        for p in presets:
            if p not in available:
                raise SystemExit(f"unknown merge preset '{p}' (available: {list(available)})")
            out.update({int(k): int(v) for k, v in available[p].items()})
        for item in pairs:
            a, _, b = item.partition(":")
            out[int(a)] = int(b)
        return out


@dataclass
class Sample:
    """One flat tree with labels and expected yields (w * L / N)."""
    name: str
    title: str
    tree: object
    branches: list[str]
    kind: np.ndarray
    weights: np.ndarray

    @classmethod
    def open(cls, path: str | Path, tree: str, lumi_pb: float, norm_events: int | None = None,
             merge: dict[int, int] | None = None, title: str | None = None) -> "Sample":
        path = Path(path)
        t = uproot.open(path)[tree]
        kind = t[LABEL_BRANCH].array(library="np").astype(int)
        if merge:
            kind = np.array([merge.get(k, k) for k in kind])
        w_raw = t[WEIGHT_BRANCH].array(library="np").astype(np.float64)
        n = norm_events or len(w_raw)          # number of generated events of the sample
        return cls(path.stem, title or SAMPLE_TITLES.get(path.stem, path.stem), t, list(t.keys()), kind,
                   w_raw * lumi_pb / n)

    def variable(self, name: str) -> np.ndarray:
        return self.tree[name].array(library="np").astype(np.float64)


def select_variables(branches, include: list[str] | None, exclude: list[str]) -> list[str]:
    """All branches (or those matching --variables patterns) except label, weight and --exclude patterns."""
    out = [b for b in branches if b not in (LABEL_BRANCH, WEIGHT_BRANCH)]
    if include:
        out = [b for b in out if any(fnmatch.fnmatchcase(b, p) for p in include)]
    return [b for b in out if not any(fnmatch.fnmatchcase(b, p) for p in exclude)]


def auto_edges(values: list[np.ndarray], bins: int, value_range=None, quantiles=(0.5, 99.5)) -> np.ndarray:
    """Bin edges over the given range, or over the central quantiles of all the values."""
    if value_range is None:
        allv = np.concatenate([v for v in values if len(v)])
        lo, hi = np.percentile(allv, quantiles)
        if lo == hi:
            hi = lo + 1
        value_range = (lo, hi)
    return np.linspace(value_range[0], value_range[1], bins + 1)


def safe_name(label: str) -> str:
    for a, b in ((" ", "_"), ("/", "_"), ("(", ""), (")", ""), ("$", ""), ("\\", "")):
        label = label.replace(a, b)
    return label


def lumi_text(lumi_pb: float, sqrt_s: float = 240.0) -> str:
    return rf"$\mathcal{{L}} = {lumi_pb / 1e6:g}~\mathrm{{ab}}^{{-1}}$" "\n" rf"$\sqrt{{s}} = {sqrt_s:g}~\mathrm{{GeV}}$"

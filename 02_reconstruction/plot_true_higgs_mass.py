#!/usr/bin/env python3
"""
Generator-level Higgs mass from the leptons descending from the Higgs boson.

Reads an lhe2root.py output (LHEPart collection), keeps the events of the chosen
kind_event codes (default -4, ZZ+H), climbs the mother chain of every final-state
lepton up to four generations and sums the four-momenta of those with a Higgs
ancestor. Plot of the weighted distribution with its statistical band.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import uproot
import vector

from plot_common import lumi_text

vector.register_awkward()
KIND_LABELS = {-4: "ZZ with H", -5: "WW with H"}


def higgs_lepton_mass(arr) -> np.ndarray:
    """Invariant mass of the final-state leptons with a Higgs among their first four ancestors."""
    pdg, status = arr["LHEPart_pdgId"], arr["LHEPart_status"]
    mother = arr["LHEPart_firstMotherIdx"]
    n_part = ak.num(pdg)
    idx = mother - 1 if ak.min(mother) >= 0 else mother        # LHE indices are 1-based (0 = no mother)

    has_higgs = ak.zeros_like(pdg, dtype=bool)
    current = idx
    for _ in range(4):                                         # mother, grandmother, ...
        valid = (current >= 0) & (current < n_part)
        safe = ak.where(valid, current, 0)
        has_higgs = has_higgs | (valid & (pdg[safe] == 25))
        current = ak.where(valid, idx[safe], -1)

    lepton = (status == 1) & (abs(pdg) >= 11) & (abs(pdg) <= 16)
    p4 = vector.zip({"pt": arr["LHEPart_pt"], "eta": arr["LHEPart_eta"], "phi": arr["LHEPart_phi"],
                     "mass": arr["LHEPart_mass"]})
    return ak.to_numpy(ak.sum(p4[lepton & has_higgs], axis=1).mass)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="lhe2root.py output")
    ap.add_argument("--kinds", nargs="+", type=int, default=[-4], help="kind_event codes (default: -4)")
    ap.add_argument("--tree", default="Events")
    ap.add_argument("--bins", type=int, default=30)
    ap.add_argument("--range", nargs=2, type=float, default=[100.0, 140.0])
    ap.add_argument("--lumi", type=float, default=10.8, help="integrated luminosity [ab^-1]")
    ap.add_argument("--norm-events", type=int, default=None, help="generated events N (default: entries)")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    with uproot.open(args.file) as f:
        arr = f[args.tree].arrays()
    n = args.norm_events or len(arr)
    w_all = ak.to_numpy(arr["Weight_weight"]) * args.lumi * 1e6 / n
    kind = ak.to_numpy(arr["kind_event"])

    import mplhep as hep
    hep.style.use("CMS")
    edges = np.linspace(*args.range, args.bins + 1)
    fig, ax = plt.subplots(figsize=(11, 7.5))
    for code, color in zip(args.kinds, ("navy", "crimson", "darkgreen")):
        sel = kind == code
        if not sel.any():
            print(f"no event with kind_event {code}")
            continue
        m = higgs_lepton_mass(arr[sel])
        w = w_all[sel]
        ok = np.isfinite(m)
        h, _ = np.histogram(m[ok], edges, weights=w[ok])
        e = np.sqrt(np.histogram(m[ok], edges, weights=w[ok] ** 2)[0])
        label = KIND_LABELS.get(code, str(code))
        ax.stairs(h, edges, color=color, lw=2, label=f"{label} (yield = {w.sum():.2f})")
        ax.stairs(h + e, edges, baseline=np.maximum(h - e, 0), fill=True, color=color, alpha=0.2, lw=0)
    ax.set_xlabel(r"$m_{H}^{\mathrm{true}}$ [GeV]")
    ax.set_ylabel("Expected events / bin")
    ax.set_title("Generator-level Higgs mass", pad=15)
    ax.set_xlim(*args.range)
    ax.grid(True, alpha=0.12)
    ax.legend(frameon=False, loc="upper left")
    fig.text(0.82, 0.93, lumi_text(args.lumi * 1e6), ha="center", va="top", fontsize=11)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "mH_true.pdf")
    print(f"Plot saved in {out / 'mH_true.pdf'}")


if __name__ == "__main__":
    main()

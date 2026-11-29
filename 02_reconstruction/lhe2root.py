#!/usr/bin/env python3
"""
Convert a MadGraph LHE file into a ROOT file with a NanoAOD-like structure.

Branches of the output tree ``Events``:

* ``LHEPart_*``  : one entry per LHE particle (pt, eta, phi, mass, pdgId, status,
                   firstMotherIdx, lastMotherIdx, incomingpz, spin), as the LHEPart
                   collection of CMS NanoAOD; ``nLHEPart`` is the multiplicity;
* ``Weight_weight`` (and ``Weight_weights`` if the file has reweighting weights);
* ``kind_event`` : generator-level classification of the event (see classify_events).

Event classification (6 final-state particles, VBS topology e+e- -> l l V V):

    -1 WW    -2 WZ    -3 ZZ    -4 ZZ+H (H->ZZ)    -5 WW+H (H->WW)      (signal)
    +1 background    +2 background with a Higgs boson                    (background)
     0 inconsistent classification (should never happen)

With ``--z-window`` the ZZ and ZZ+H categories additionally require the two
highest-pT final-state charged leptons to have |m_ll - m_Z| below the window
(used for the 6-charged-lepton samples).
"""
from __future__ import annotations

import argparse

import awkward as ak
import numpy as np
import pylhe
import uproot

MZ = 91.1876                       # GeV
N_FINAL_PARTICLES = 6              # final-state particles of the generated process


# ----------------------------------------------------------------------------------------------
# input / output
# ----------------------------------------------------------------------------------------------
def read_lhe(path: str):
    """Events as an awkward array and the cross section [pb] of the LHE header."""
    lhe = pylhe.LHEFile.fromfile(path)
    xs = float(lhe.init.procInfo[0].xSection)
    if hasattr(pylhe, "read_lhe_with_attributes"):          # older pylhe versions
        events = pylhe.to_awkward(pylhe.read_lhe_with_attributes(path))
    else:
        events = pylhe.to_awkward(lhe.events)
    return events, xs


def build_branches(arr, kind_event) -> dict:
    """LHEPart-like collection, weights and event label."""
    p = arr.particles
    v = p.vector
    lhepart = ak.zip({
        "eta": ak.values_astype(v.eta, np.float32),
        "firstMotherIdx": p.mother1,                       # 1-based LHE convention, 0 = none
        "incomingpz": ak.where(p.status == -1, v.pz, -999),
        "lastMotherIdx": p.mother2,
        "mass": ak.values_astype(v.M, np.float32),
        "pdgId": p.id,
        "phi": ak.values_astype(v.phi, np.float32),
        "pt": ak.values_astype(v.pt, np.float32),
        "spin": p.spin,
        "status": p.status,
    })
    weight = {"weight": arr.eventinfo.weight}
    if "weights" in ak.fields(arr):                         # MG reweighting / systematics weights
        weight["weights"] = arr.weights.values
    return {"LHEPart": lhepart, "Weight": ak.zip(weight), "kind_event": kind_event}


def write_root(path: str, branches: dict, tree: str = "Events") -> None:
    with uproot.recreate(path) as f:
        f.mktree(tree, {k: ak.type(v) for k, v in branches.items()})
        f[tree].extend(branches)


# ----------------------------------------------------------------------------------------------
# classification
# ----------------------------------------------------------------------------------------------
def leading_pair_mass(arr):
    """Invariant mass of the two highest-pT final-state charged leptons (-1 if fewer than 2)."""
    p, v = arr.particles, arr.particles.vector
    lep = ak.zip({"px": v.px, "py": v.py, "pz": v.pz, "e": v.e, "pt": np.hypot(v.px, v.py)})
    abs_id = abs(p.id)
    is_charged = (p.status == 1) & ((abs_id == 11) | (abs_id == 13) | (abs_id == 15))
    lep = lep[is_charged]
    lep = ak.pad_none(lep[ak.argsort(lep.pt, axis=1, ascending=False)], 2, axis=1, clip=True)
    l1, l2 = lep[:, 0], lep[:, 1]
    m2 = (l1.e + l2.e) ** 2 - (l1.px + l2.px) ** 2 - (l1.py + l2.py) ** 2 - (l1.pz + l2.pz) ** 2
    return ak.fill_none(np.sqrt(ak.where(m2 > 0, m2, 0)), -1.0)


def classify_events(arr, z_window: float | None = None) -> np.ndarray:
    """
    kind_event code of every event, from the mother chain of the final-state particles.

    * tag leptons: final e/nu_e whose mother is an incoming beam particle (2 required);
    * boson leptons: final particles from an intermediate (status 2) Z or W produced by the beams;
    * Higgs leptons: final particles from a Z/W whose mother is an intermediate H produced by the beams.
    Events without exactly N_FINAL_PARTICLES final-state particles never enter the signal categories.
    """
    part = ak.zip({"pdgId": arr.particles.id, "status": arr.particles.status,
                   "mother1": ak.values_astype(arr.particles.mother1, np.int64)})
    there_is_higgs = ak.to_numpy(ak.any(abs(part.pdgId) == 25, axis=1))
    final = part[part.status == 1]
    has_n_final = ak.num(final) == N_FINAL_PARTICLES
    if len(final) == 0:
        return np.where(there_is_higgs, 2, 1).astype(np.int32)

    # LHE mother indices are 1-based: index - 1 is the position in the particle list
    mother = part[final.mother1 - 1]
    granmother = part[mother.mother1 - 1]
    grangranmother = part[granmother.mother1 - 1]

    is_tag = ((abs(final.pdgId) == 11) | (abs(final.pdgId) == 12)) & (mother.status == -1)
    n_tag = ak.where(has_n_final, ak.sum(is_tag, axis=1), -1)

    from_boson = ((abs(mother.pdgId) == 23) | (abs(mother.pdgId) == 24)) & (mother.status == 2)
    from_higgs = (abs(mother.pdgId) == 25) & (mother.status == 2)
    boson_from_beams = from_boson & (granmother.status == -1)
    boson_from_higgs = from_boson & (granmother.status == 2) & (abs(granmother.pdgId) == 25) \
        & (grangranmother.status == -1)

    n_boson_lep = ak.sum(from_boson, axis=1)
    nZ = ak.sum(boson_from_beams & (abs(mother.pdgId) == 23), axis=1)
    nW = ak.sum(boson_from_beams & (abs(mother.pdgId) == 24), axis=1)
    nH = ak.sum(from_higgs & (granmother.status == -1), axis=1)
    nZ_from_H = ak.sum(boson_from_higgs & (abs(mother.pdgId) == 23), axis=1)
    nW_from_H = ak.sum(boson_from_higgs & (abs(mother.pdgId) == 24), axis=1)

    in_z_window = True
    if z_window is not None:
        in_z_window = abs(leading_pair_mass(arr) - MZ) < z_window

    two_tags = n_tag == 2
    is_ZZ = (nZ == 4) & two_tags & in_z_window
    is_WZ = (nZ == 2) & (nW == 2) & two_tags
    is_WW = (nW == 4) & two_tags
    is_HZ = (nH == 2) & (nZ_from_H == 2) & two_tags & in_z_window
    is_HW = (nH == 2) & (nW_from_H == 2) & two_tags
    is_vbs = two_tags & (n_boson_lep == 4) & (is_ZZ | is_WZ | is_WW)

    np_ = lambda x: ak.to_numpy(x).astype(bool)
    kind = np.where(np_(is_WW), -1, np.where(np_(is_WZ), -2, np.where(np_(is_ZZ), -3, 0)))
    not_vbs = np.where(np_(is_HZ), -4, np.where(np_(is_HW), -5, np.where(there_is_higgs, 2, 1)))
    return np.where(np_(is_vbs), kind, not_vbs).astype(np.int32)


# ----------------------------------------------------------------------------------------------
def convert(lhe_path: str, root_path: str, z_window: float | None = None, verbose: bool = True) -> dict:
    """Convert one LHE file; returns the number of events per kind_event code."""
    arr, xs = read_lhe(lhe_path)
    w = ak.to_numpy(arr.eventinfo.weight)
    kind = classify_events(arr, z_window)
    write_root(root_path, build_branches(arr, kind))
    counts = {int(k): int(n) for k, n in zip(*np.unique(kind, return_counts=True))}
    if verbose:
        # MadGraph 'average' weights: every event carries sigma, so mean(w) must match the header
        print(f"{lhe_path}: {len(w)} events, sigma(header) = {xs:.6g} pb, mean weight = {w.mean():.6g} pb")
        print(f"  kind_event counts: {counts}  ->  {root_path}")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lhe", help="input .lhe or .lhe.gz file")
    ap.add_argument("root", help="output .root file")
    ap.add_argument("--z-window", type=float, default=None,
                    help="|m_ll - m_Z| window [GeV] on the leading charged-lepton pair for ZZ and ZZ+H")
    args = ap.parse_args()
    convert(args.lhe, args.root, args.z_window)


if __name__ == "__main__":
    main()

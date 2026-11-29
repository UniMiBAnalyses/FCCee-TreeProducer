#!/usr/bin/env python3
"""
Event reconstruction and kinematic variables from the lhe2root.py output.

The final-state particles of every event are split into charged leptons and
neutrinos (the neutrinos are summed into one invisible four-vector, the only
quantity accessible at detector level) and the event is assigned to a final-state
category; for each category the charged leptons are paired and kinematic
variables are computed:

    6 charged leptons, no neutrinos   reco6lep.root           Z1, Z2, tag-pair assignment (chi2 on the masses)
                                      allpairs6lep.root       single leptons + all 9 opposite-charge pairs by mass rank
                                      reco6lep_allpairs.root  union of the two above
                                      pair6lep.root           the opposite-charge pair closest to m_Z
    4 charged leptons + neutrinos     reco4lep.root           single leptons + all 4 opposite-charge pairs by mass rank
                                      pair4lep.root           highest-pT OS same-flavour pair (+ neutrinos)
                                      pair4lep_other.root     the complementary pair
    2 charged leptons + neutrinos     pair2lep.root           the pair + dilepton/missing-momentum variables (mT, mT2, ...)

Every output tree is flat (one value per event per branch) and also contains
``kind_events`` (generator label) and ``Weight_weight`` (event weight).
Events whose reconstruction fails (e.g. no valid pairing) get NaN.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import awkward as ak
import numpy as np
import uproot
import vector

vector.register_awkward()

MZ, MW = 91.1876, 80.379           # GeV
SQRT_S = 240.0                     # GeV, e+e- centre-of-mass energy (recoil masses)
N_FINAL_PARTICLES = 6

LABEL_BRANCH_IN, LABEL_BRANCH_OUT = "kind_event", "kind_events"
WEIGHT_BRANCH = "Weight_weight"

OUTPUTS = ["reco6lep", "allpairs6lep", "reco6lep_allpairs", "pair6lep",
           "reco4lep", "pair4lep", "pair4lep_other", "pair2lep"]
KIND_NAMES = {1: "Bkg", 2: "Bkg with H", -1: "WW", -2: "WZ", -3: "ZZ", -4: "ZZ with H", -5: "WW with H"}


# ----------------------------------------------------------------------------------------------
# particles and categories
# ----------------------------------------------------------------------------------------------
def p4(obj):
    return vector.zip({"pt": obj.pt, "eta": obj.eta, "phi": obj.phi, "mass": obj.mass})


def beam_p4(like):
    """Initial state (0, 0, 0, sqrt(s)), with one entry per event of `like`."""
    zero = ak.zeros_like(like)
    return vector.zip({"px": zero, "py": zero, "pz": zero, "E": zero + SQRT_S})


def select_particles(arr):
    """Final-state charged leptons (record per lepton) and summed neutrino four-vector per event."""
    part = ak.zip({"pt": arr["LHEPart_pt"], "eta": arr["LHEPart_eta"], "phi": arr["LHEPart_phi"],
                   "mass": arr["LHEPart_mass"], "pdgId": arr["LHEPart_pdgId"], "status": arr["LHEPart_status"]})
    final = part[part.status == 1]
    apdg = abs(final.pdgId)
    is_charged = (apdg == 11) | (apdg == 13) | (apdg == 15)
    is_nu = (apdg == 12) | (apdg == 14) | (apdg == 16)
    chlep = final[is_charged][["pt", "eta", "phi", "mass", "pdgId"]]
    nus = vector.zip({"pt": final.pt[is_nu], "eta": final.eta[is_nu], "phi": final.phi[is_nu],
                      "mass": final.mass[is_nu]})
    return chlep, ak.sum(nus, axis=1)


def categories(chlep, neutrinos) -> dict[str, np.ndarray]:
    """Final-state category of every event (by number of charged leptons and presence of neutrinos)."""
    n_lep = ak.to_numpy(ak.num(chlep))
    has_nu = ak.to_numpy(neutrinos.pt) >= 1e-9
    cats = {"6l": (n_lep == 6) & ~has_nu, "4l2v": (n_lep == 4) & has_nu, "2l4v": (n_lep == 2) & has_nu}
    other = ~(cats["6l"] | cats["4l2v"] | cats["2l4v"])
    if other.any():
        print(f"  [warn] {int(other.sum())} events in unexpected final states (ignored)")
    return cats


# ----------------------------------------------------------------------------------------------
# lepton pairs
# ----------------------------------------------------------------------------------------------
def build_pairs(chlep):
    """All opposite-charge lepton pairs; i = higher-pT lepton, j = lower-pT lepton."""
    i, j = ak.unzip(ak.combinations(ak.local_index(chlep), 2))
    swap = chlep.pt[i] < chlep.pt[j]
    i, j = ak.where(swap, j, i), ak.where(swap, i, j)
    li, lj = chlep[i], chlep[j]
    v1, v2 = p4(li), p4(lj)
    pair = v1 + v2
    dphi, deta = v1.deltaphi(v2), v1.deltaeta(v2)

    same_flavour = abs(li.pdgId) == abs(lj.pdgId)
    opposite_charge = li.pdgId * lj.pdgId < 0
    pairs = ak.zip({
        "i": i, "j": j,
        "is_os_sf": opposite_charge & same_flavour,
        "is_os_df": opposite_charge & ~same_flavour,
        "is_tag": (abs(li.pdgId) == 11) & (abs(lj.pdgId) == 11),      # e+e- pair: tag candidate
        "m": pair.mass, "dphi": abs(dphi), "deta": abs(deta), "dr": np.sqrt(dphi ** 2 + deta ** 2),
        "pt": pair.pt, "px": pair.px, "py": pair.py, "pz": pair.pz, "eta": pair.eta, "phi": pair.phi,
        "pt_i": li.pt, "pt_j": lj.pt, "eta_i": abs(li.eta), "eta_j": abs(lj.eta),
        "phi_i": li.phi, "phi_j": lj.phi, "pdg_i": li.pdgId, "pdg_j": lj.pdgId,
        "px_i": v1.px, "px_j": v2.px, "py_i": v1.py, "py_j": v2.py, "pz_i": v1.pz, "pz_j": v2.pz,
    })
    return pairs[opposite_charge]


PAIR_VARIABLES = ["is_os_sf", "is_os_df", "is_tag", "m", "dphi", "deta", "dr", "pt", "px", "py", "pz", "eta",
                  "phi", "pt_i", "pt_j", "eta_i", "eta_j", "phi_i", "phi_j", "pdg_i", "pdg_j",
                  "px_i", "px_j", "py_i", "py_j", "pz_i", "pz_j"]


def pair_columns(pair) -> dict:
    return {name: pair[name] for name in PAIR_VARIABLES}


def pair_max_pt(pairs):
    """Highest-pT opposite-sign same-flavour pair (highest-pT pair if there is none)."""
    best = ak.argmax(ak.where(pairs.is_os_sf, pairs.pt, -1e9), axis=1, keepdims=True)
    return ak.firsts(pairs[best])


def pair_best_z(pairs):
    """Opposite-charge pair with mass closest to m_Z."""
    best = ak.argmin(abs(pairs.m - MZ), axis=1, keepdims=True)
    return ak.firsts(pairs[best])


def complementary_pair(pairs, chosen):
    """First pair sharing no lepton with `chosen` (4-lepton events)."""
    free = ((pairs.i != chosen.i) & (pairs.i != chosen.j) & (pairs.j != chosen.i) & (pairs.j != chosen.j))
    return ak.firsts(pairs[ak.fill_none(free, False)])


def leptons_by_pt(chlep, n: int) -> dict:
    """pt, |eta|, phi, pdgId of the n leptons ordered by decreasing pT."""
    srt = ak.pad_none(chlep[ak.argsort(chlep.pt, axis=1, ascending=False)], n, axis=1, clip=True)
    out = {}
    for k in range(n):
        lep = srt[:, k]
        out.update({f"pt_lep{k + 1}": lep.pt, f"eta_lep{k + 1}": abs(lep.eta),
                    f"phi_lep{k + 1}": lep.phi, f"pdg_lep{k + 1}": lep.pdgId})
    return out


def ranked_pairs(pairs, ranks: list[str], neutrinos=None) -> dict:
    """Variables of the opposite-charge pairs ordered by increasing mass (NaN if a rank is missing)."""
    srt = pairs[ak.argsort(pairs.m, axis=1)]
    out = {}
    for k, r in enumerate(ranks):
        pk = ak.firsts(srt[:, k:k + 1])
        out.update({f"m_{r}": pk.m, f"dphi_{r}": pk.dphi, f"deta_{r}": pk.deta, f"dr_{r}": pk.dr,
                    f"pt_{r}": pk.pt, f"eta_{r}": pk.eta, f"phi_{r}": pk.phi, f"is_os_sf_{r}": pk.is_os_sf})
        if neutrinos is not None:      # W-like transverse mass of the pair with the missing momentum
            out[f"mT_{r}_nu"] = np.sqrt(2 * pk.pt * neutrinos.pt * (1 - np.cos(pk.phi - neutrinos.phi)))
    return out


def neutrino_columns(neutrinos, with_mass: bool = True) -> dict:
    out = {"neutrinos_pt": neutrinos.pt, "neutrinos_eta": abs(neutrinos.eta), "neutrinos_phi": neutrinos.phi}
    if with_mass:
        out["neutrinos_m"] = neutrinos.mass
    return out


# ----------------------------------------------------------------------------------------------
# 6 charged leptons
# ----------------------------------------------------------------------------------------------
def reco_6l(pairs) -> dict:
    """
    Assign the 6 leptons to a tag pair T and two bosons V1, V2.

    Candidates: triplets of non-overlapping opposite-sign same-flavour pairs with at least one
    e+e- pair (no neutrinos: charge and lepton flavour are conserved, so 3 OS-SF pairs must
    exist). Every e+e- pair of a triplet is tried as T; the assignment minimising
    chi2 = sum_V min((m_V - m_W)^2, (m_V - m_Z)^2) is kept. V1 is the higher-pT boson.
    Events without a valid triplet get NaN.
    """
    p1, p2, p3 = ak.unzip(ak.combinations(pairs, 3))
    idx = [p1.i, p1.j, p2.i, p2.j, p3.i, p3.j]
    distinct = ak.ones_like(p1.i, dtype=bool)
    for a in range(6):
        for b in range(a + 1, 6):
            distinct = distinct & (idx[a] != idx[b])
    valid = distinct & p1.is_os_sf & p2.is_os_sf & p3.is_os_sf & (p1.is_tag | p2.is_tag | p3.is_tag)
    p1, p2, p3 = p1[valid], p2[valid], p3[valid]

    # order the three pairs by decreasing pT
    hi = ak.where(p1.pt > p2.pt, ak.where(p1.pt > p3.pt, p1, p3), ak.where(p2.pt > p3.pt, p2, p3))
    lo = ak.where(p1.pt > p2.pt, ak.where(p2.pt > p3.pt, p3, p2), ak.where(p1.pt > p3.pt, p3, p1))
    mid = ak.where(p1.pt > p2.pt, ak.where(p1.pt > p3.pt, ak.where(p3.pt > p2.pt, p3, p2), p1),
                   ak.where(p2.pt > p3.pt, ak.where(p1.pt > p3.pt, p1, p3), p2))

    configs = ak.concatenate([ak.zip({"T": hi, "V1": mid, "V2": lo}),
                              ak.zip({"T": mid, "V1": hi, "V2": lo}),
                              ak.zip({"T": lo, "V1": hi, "V2": mid})], axis=1)
    configs = configs[configs.T.is_tag]
    chi2 = sum(ak.where((V.m - MW) ** 2 < (V.m - MZ) ** 2, (V.m - MW) ** 2, (V.m - MZ) ** 2)
               for V in (configs.V1, configs.V2))
    best = ak.firsts(configs[ak.argmin(chi2, axis=1, keepdims=True)])
    T, V1, V2 = best.T, best.V1, best.V2

    vec = lambda P: vector.zip({"pt": P.pt, "eta": P.eta, "phi": P.phi, "mass": P.m})
    init = beam_p4(T.pt)
    out = {"m_recoil_H": (init - (vec(V1) + vec(V2))).mass, "m_recoil_ee": (init - vec(T)).mass,
           "m_Z1": V1.m, "m_Z2": V2.m, "m_Tag": T.m, "m_ZZ": (vec(V1) + vec(V2)).mass}
    for name, P in (("Z1", V1), ("Z2", V2), ("Tag", T)):
        out.update({f"dphi_{name}": P.dphi, f"deta_{name}": P.deta, f"dr_{name}": P.dr, f"pt_{name}": P.pt,
                    f"phi_{name}_1": P.phi_i, f"eta_{name}_1": P.eta_i, f"pt_{name}_1": P.pt_i,
                    f"phi_{name}_2": P.phi_j, f"eta_{name}_2": P.eta_j, f"pt_{name}_2": P.pt_j})
    return out


def all_pairs_6l(pairs, chlep) -> dict:
    """Single leptons by pT, the 9 opposite-charge pairs by mass rank, the 6-lepton system."""
    out = leptons_by_pt(chlep, 6)
    out.update(ranked_pairs(pairs, [f"rank{k}" for k in range(1, 10)]))
    system = ak.sum(p4(chlep), axis=1)
    out["m_6l"] = system.mass
    out["m_recoil_6l"] = (beam_p4(system.pt) - system).mass
    return out


# ----------------------------------------------------------------------------------------------
# 4 charged leptons + neutrinos
# ----------------------------------------------------------------------------------------------
def reco_4l(pairs, neutrinos, chlep) -> dict:
    """
    Single leptons by pT, the 4 opposite-charge pairs by mass rank (min, midlow, midhigh, max)
    with their transverse mass against the missing momentum, and global variables.

    No ZZ/WW/WZ hypothesis is imposed: a 'best pair' choice on the masses would be biased
    against WZ, where the W decay neutrino cannot be separated from the other one.
    """
    out = leptons_by_pt(chlep, 4)
    out.update(ranked_pairs(pairs, ["min", "midlow", "midhigh", "max"], neutrinos))
    system = ak.sum(p4(chlep), axis=1)
    out["m_4l"] = system.mass
    out.update(neutrino_columns(neutrinos))
    out["m_recoil_4l"] = (beam_p4(system.pt) - system).mass     # = neutrinos_m by momentum conservation
    out["dphi_sys_nu"] = abs(system.deltaphi(neutrinos))
    return out


# ----------------------------------------------------------------------------------------------
# 2 charged leptons + neutrinos
# ----------------------------------------------------------------------------------------------
def mt2_ll(lep1, lep2, neutrinos) -> np.ndarray:
    """Stransverse mass of the two leptons with massless invisible particles (requires the mt2 package)."""
    import mt2
    a = lambda x: ak.to_numpy(ak.fill_none(x, np.nan)).astype(np.float64)
    return mt2.mt2(a(lep1.mass), a(lep1.px), a(lep1.py), a(lep2.mass), a(lep2.px), a(lep2.py),
                   a(neutrinos.px), a(neutrinos.py), 0.0, 0.0)


def cos_theta_star(lep1, lep2):
    """cos(theta*) of lep1 in the dilepton rest frame, with respect to the dilepton flight direction."""
    dilep = lep1 + lep2
    E, M = dilep.energy, dilep.mass
    P = np.sqrt(dilep.px ** 2 + dilep.py ** 2 + dilep.pz ** 2)
    p1_dot_P = lep1.px * dilep.px + lep1.py * dilep.py + lep1.pz * dilep.pz
    p1_long = (E * p1_dot_P - P ** 2 * lep1.energy) / (M * P + 1e-8)       # boost along P
    e1 = (M ** 2 + lep1.mass ** 2 - lep2.mass ** 2) / (2 * M)              # two-body kinematics
    p1 = np.sqrt(np.maximum(e1 ** 2 - lep1.mass ** 2, 0.0))
    return ak.where(p1 > 0, p1_long / p1, 0.0)


def reco_2l(chlep, neutrinos) -> dict:
    """Variables of the two-charged-lepton category: the dilepton pair, the missing momentum and their combinations."""
    srt = ak.pad_none(chlep[ak.argsort(chlep.pt, axis=1, ascending=False)], 2, axis=1, clip=True)
    l1, l2 = p4(srt[:, 0]), p4(srt[:, 1])
    dilep = l1 + l2
    sum_pt = l1.pt + l2.pt
    is_sf = abs(srt[:, 0].pdgId) == abs(srt[:, 1].pdgId)
    is_os = srt[:, 0].pdgId * srt[:, 1].pdgId < 0
    et_ll = np.sqrt(dilep.mass ** 2 + dilep.pt ** 2)
    system = dilep + neutrinos
    return {
        "pt_asym": ak.where(sum_pt > 0, abs(l1.pt - l2.pt) / sum_pt, 0.0),
        "mt_lep1_met": np.sqrt(2 * l1.pt * neutrinos.pt * (1 - np.cos(l1.deltaphi(neutrinos)))),
        "mt_lep2_met": np.sqrt(2 * l2.pt * neutrinos.pt * (1 - np.cos(l2.deltaphi(neutrinos)))),
        "balance": np.hypot(dilep.px + neutrinos.px, dilep.py + neutrinos.py),
        "is_sf": is_sf, "is_os_sf": is_os & is_sf, "is_os_df": is_os & ~is_sf,
        # same-flavour pair compatible with a Z (15 GeV window)
        "is_tag": is_sf & (abs(dilep.mass - MZ) < 15.0),
        "mt_ll_met": np.sqrt(dilep.mass ** 2 + 2 * (et_ll * neutrinos.pt - dilep.px * neutrinos.px
                                                    - dilep.py * neutrinos.py)),
        "dphi_ll_met": dilep.deltaphi(neutrinos),
        "pt_ll_met": np.hypot(dilep.px + neutrinos.px, dilep.py + neutrinos.py),
        "pt_ratio_ll_met": dilep.pt / (neutrinos.pt + 1e-8),
        "m_llnu": system.mass, "pt_llnu": system.pt, "phi_llnu": system.phi,
        "mt2_ll": mt2_ll(l1, l2, neutrinos),
        "cos_theta_star": cos_theta_star(l1, l2),
    }


# ----------------------------------------------------------------------------------------------
# per-file processing and output
# ----------------------------------------------------------------------------------------------
def process(arr, wanted: set[str]) -> dict[str, dict]:
    """Columns of every requested output for one input file."""
    n_final = ak.to_numpy(ak.sum(arr["LHEPart_status"] == 1, axis=1))
    if (n_final != N_FINAL_PARTICLES).any():
        print(f"  [warn] {int((n_final != N_FINAL_PARTICLES).sum())} events without {N_FINAL_PARTICLES} "
              f"final-state particles (ignored)")
        arr = arr[n_final == N_FINAL_PARTICLES]
    chlep, neutrinos = select_particles(arr)
    cats = categories(chlep, neutrinos)
    labels = {"kind_events": ak.to_numpy(arr[LABEL_BRANCH_IN]), WEIGHT_BRANCH: ak.to_numpy(arr[WEIGHT_BRANCH])}
    tag = lambda m: {k: v[m] for k, v in labels.items()}
    out: dict[str, dict] = {}

    m = cats["6l"]
    if m.any() and wanted & {"reco6lep", "allpairs6lep", "reco6lep_allpairs", "pair6lep"}:
        pairs = build_pairs(chlep[m])
        reco = reco_6l(pairs) if wanted & {"reco6lep", "reco6lep_allpairs"} else {}
        allp = all_pairs_6l(pairs, chlep[m]) if wanted & {"allpairs6lep", "reco6lep_allpairs"} else {}
        out["reco6lep"] = {**reco, **tag(m)}
        out["allpairs6lep"] = {**allp, **tag(m)}
        out["reco6lep_allpairs"] = {**reco, **allp, **tag(m)}
        out["pair6lep"] = {**pair_columns(pair_best_z(pairs)), **tag(m)}

    m = cats["4l2v"]
    if m.any() and wanted & {"reco4lep", "pair4lep", "pair4lep_other"}:
        pairs, nu = build_pairs(chlep[m]), neutrinos[m]
        best = pair_max_pt(pairs)
        out["reco4lep"] = {**reco_4l(pairs, nu, chlep[m]), **tag(m)}
        out["pair4lep"] = {**pair_columns(best), **neutrino_columns(nu, False), **tag(m)}
        out["pair4lep_other"] = {**pair_columns(complementary_pair(pairs, best)),
                                 **neutrino_columns(nu, False), **tag(m)}

    m = cats["2l4v"]
    if m.any() and "pair2lep" in wanted:
        pairs, nu = build_pairs(chlep[m]), neutrinos[m]
        out["pair2lep"] = {**pair_columns(pair_max_pt(pairs)), **neutrino_columns(nu),
                           **reco_2l(chlep[m], nu), **tag(m)}

    for name, m in cats.items():
        if m.any():
            print(f"  {name:5s}: {int(m.sum())} events")
    return {k: v for k, v in out.items() if k in wanted}


def to_numpy(col) -> np.ndarray:
    """Flat numpy column; missing values (failed reconstruction) become NaN."""
    if isinstance(col, np.ndarray):
        return col
    if ak.any(ak.is_none(col, axis=0)):
        return ak.to_numpy(ak.fill_none(ak.values_astype(col, np.float64), np.nan))
    return ak.to_numpy(col)


def write_tree(path: Path, columns: dict, tree: str = "Events") -> None:
    data = {k: to_numpy(v) for k, v in columns.items()}
    with uproot.recreate(path) as f:
        f.mktree(tree, {k: v.dtype for k, v in data.items()})
        f[tree].extend(data)


def kind_table(kind: np.ndarray, title: str) -> None:
    print(f"\n{title}: {len(kind)} events")
    for code, name in KIND_NAMES.items():
        n = int((kind == code).sum())
        if n:
            print(f"  {name:<11s} {n:>10d} {100 * n / max(len(kind), 1):8.2f}%")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="ROOT file or directory of ROOT files (lhe2root.py output)")
    ap.add_argument("--output", required=True, help="output directory")
    ap.add_argument("--tree", default="Events")
    ap.add_argument("--outputs", nargs="+", choices=OUTPUTS, default=OUTPUTS, help="outputs to write (default: all)")
    args = ap.parse_args()

    inp = Path(args.input)
    files = sorted(inp.glob("*.root")) if inp.is_dir() else [inp]
    if not files:
        raise SystemExit(f"no ROOT file in {inp}")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    collected: dict[str, list[dict]] = {}
    for path in files:
        print(f"\nProcessing {path}")
        with uproot.open(path) as f:
            arr = f[args.tree].arrays()
        for name, cols in process(arr, set(args.outputs)).items():
            collected.setdefault(name, []).append(cols)

    print("\nWriting outputs")
    for name, chunks in collected.items():
        cols = {k: (np.concatenate([to_numpy(c[k]) for c in chunks]) if len(chunks) > 1 else chunks[0][k])
                for k in chunks[0]}
        write_tree(out_dir / f"{name}.root", cols, args.tree)
        kind_table(to_numpy(cols["kind_events"]), f"{name}.root")


if __name__ == "__main__":
    main()

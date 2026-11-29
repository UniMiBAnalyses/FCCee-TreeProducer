"""
Expected significance of counting datacards versus integrated luminosity.

Shared by scan_cards.py (any set of datacards, e.g. the kinematic analyses) and
scan_nn.py (NN signal regions). Four estimates are provided for every point:

* Combine            : ``combine -M Significance -t -1 --expectSignal=1`` on the card with all
                       rates and observations scaled (Asimov dataset, nuisances profiled);
* Combine (no nuis.) : same, with the lnN / autoMCStats lines removed;
* S/sqrt(B)          : sqrt( sum_i S_i^2 / B_i ) over the channels;
* Asimov (analytic)  : sqrt( sum_i 2[(S_i+B_i) ln(1+S_i/B_i) - S_i] ).

Processes with id <= 0 are signal, id > 0 background (Combine convention). Yields
can be re-weighted with separate factors for signal and background (e.g. branching
ratio extrapolations or cross-section variations).

If Combine does not converge (typical at large Z) other minimiser options are tried;
if it still fails the point is computed with a Python replica of the same likelihood
(Poisson x lnN constraints, profiled) and flagged as 'replica'. Results are cached on
disk by card content and scale factors.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

_is_int = lambda x: re.fullmatch(r"-?\d+", x) is not None


# ----------------------------------------------------------------------------------------------
# datacards
# ----------------------------------------------------------------------------------------------
def parse_card(path) -> dict:
    """Counting datacard -> bins, observation, (bin, process, id, rate) columns, lnN nuisances."""
    d = {"nus": []}
    for line in open(path):
        p = line.split()
        if not p or p[0].startswith(("#", "-")):
            continue
        k = p[0]
        if k == "shapes":
            raise ValueError(f"{path}: shape datacards are not supported by the luminosity scan (use 'counting')")
        if k == "bin":
            d["cbin" if "bins" in d else "bins"] = p[1:]
        elif k == "observation":
            d["obs"] = [float(x) for x in p[1:]]
        elif k == "process":
            if all(_is_int(x) for x in p[1:]):
                d["id"] = [int(x) for x in p[1:]]
            else:
                d["proc"] = p[1:]
        elif k == "rate":
            d["rate"] = np.array(p[1:], float)
        elif len(p) > 2 and p[1] in ("lnN", "lnU"):
            d["nus"].append((k, p[1], p[2:]))
    return d


_parsed: dict = {}


def parsed(path) -> dict:
    path = str(path)
    if path not in _parsed:
        _parsed[path] = parse_card(path)
    return _parsed[path]


def per_bin_s_b(path, scale_sig: float = 1.0, scale_bkg: float = 1.0) -> dict[str, tuple[float, float]]:
    """{channel: (S, B)} of a card."""
    d = parsed(path)
    out: dict = {}
    for b, i, r in zip(d["cbin"], d["id"], d["rate"]):
        s, bk = out.get(b, (0.0, 0.0))
        out[b] = (s + r * scale_sig, bk) if i <= 0 else (s, bk + r * scale_bkg)
    return out


def merge_py(pairs, out) -> None:
    """Python equivalent of combineCards.py: channels renamed with the label, same-name nuisances correlated."""
    bins, obs, cb, pr, ids, rt, nus = [], [], [], [], [], [], {}
    ncols = 0
    for lab, path in pairs:
        d = parse_card(path)
        mp = {b: (lab if len(d["bins"]) == 1 else f"{lab}_{b}") for b in d["bins"]}
        bins += [mp[b] for b in d["bins"]]
        obs += d["obs"]
        cb += [mp[b] for b in d["cbin"]]
        pr += d["proc"]
        ids += d["id"]
        rt += list(d["rate"])
        n = len(d["proc"])
        here = {name: (typ, vals) for name, typ, vals in d["nus"]}
        for name in list(nus) + [x for x in here if x not in nus]:
            typ, vals = here.get(name, (nus.get(name, ["lnN"])[0], ["-"] * n))
            if name not in nus:
                nus[name] = [typ, ["-"] * ncols]
            nus[name][1] += list(vals)
        ncols += n
    with open(out, "w") as f:
        f.write(f"imax {len(bins)}\njmax *\nkmax *\n" + "-" * 80 + "\n")
        f.write("bin          " + " ".join(bins) + "\n")
        f.write("observation  " + " ".join(f"{o:.8g}" for o in obs) + "\n" + "-" * 80 + "\n")
        f.write("bin          " + " ".join(cb) + "\n")
        f.write("process      " + " ".join(pr) + "\n")
        f.write("process      " + " ".join(str(i) for i in ids) + "\n")
        f.write("rate         " + " ".join(f"{r:.8g}" for r in rt) + "\n" + "-" * 80 + "\n")
        for name, (typ, vals) in nus.items():
            f.write(f"{name:<12s} {typ} " + " ".join(vals) + "\n")


def merge_cards(pairs, out, use_combine: bool) -> str:
    """Combine several cards into one (combineCards.py if available, Python merge otherwise)."""
    out = str(out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    if len(pairs) == 1:
        shutil.copyfile(pairs[0][1], out)
        return out
    if use_combine and shutil.which("combineCards.py"):
        arg = " ".join(f"{lab}={os.path.abspath(p)}" for lab, p in pairs)
        r = subprocess.run(f"combineCards.py {arg} > {out}", shell=True, capture_output=True, text=True)
        if r.returncode == 0 and os.path.getsize(out) > 0:
            return out
        print("   combineCards.py failed, using the Python merge:", (r.stderr or "")[-200:])
    merge_py(pairs, out)
    return out


# ----------------------------------------------------------------------------------------------
# significance estimates
# ----------------------------------------------------------------------------------------------
def asimov(S: float, B: float) -> float:
    if S <= 0 or B <= 0:
        return 0.0
    return float(np.sqrt(max(0.0, 2.0 * ((S + B) * np.log1p(S / B) - S))))


def analytic_curves(channels: list[tuple[float, float]], lumis, l_nominal: float):
    """S/sqrt(B) and Asimov curves (quadrature sum over the channels) at every luminosity."""
    ana, asi = [], []
    for L in lumis:
        k = L / l_nominal
        ana.append(float(np.sqrt(sum((S * k) ** 2 / (B * k) for S, B in channels if B > 0 and S > 0))))
        asi.append(float(np.sqrt(sum(asimov(S * k, B * k) ** 2 for S, B in channels))))
    return ana, asi


def _kappa(v):
    if v == "-":
        return 1.0, 1.0
    if "/" in v:
        lo, hi = map(float, v.split("/"))
        return lo, hi
    k = float(v)
    return 1.0 / k, k


def _minimize(f, x0):
    """Damped Newton with numerical derivatives (no scipy needed); returns the minimum of f."""
    x = np.array(x0, float)
    fx = f(x)
    n = len(x)
    for _ in range(200):
        h = 1e-5
        g, H = np.zeros(n), np.zeros((n, n))
        for i in range(n):
            e = np.zeros(n); e[i] = h
            g[i] = (f(x + e) - f(x - e)) / (2 * h)
            for j in range(i, n):
                d = np.zeros(n); d[j] = h
                H[i, j] = H[j, i] = (f(x + e + d) - f(x + e - d) - f(x - e + d) + f(x - e - d)) / (4 * h * h)
        if np.max(np.abs(g)) < 1e-10:
            break
        w, V = np.linalg.eigh(H)
        step = -V @ ((V.T @ g) / np.maximum(np.abs(w), 1e-6))
        t, moved, fn = 1.0, False, fx
        while t > 1e-10:
            fn = f(x + t * step)
            if fn <= fx:
                x, moved = x + t * step, True
                break
            t *= 0.5
        if not moved or abs(fx - fn) < 1e-13 * max(1.0, abs(fx)):
            fx = fn if moved else fx
            break
        fx = fn
    return fx


def replica_z(card, scale_sig: float, scale_bkg: float, stat_only: bool = False) -> float:
    """Asimov significance (mu=1 vs mu=0) of the Combine likelihood (Poisson x lnN), without Combine."""
    d = parsed(card)
    cb = np.array(d["cbin"])
    channels = list(dict.fromkeys(cb))
    idx = np.array([channels.index(b) for b in cb])
    sig = np.array(d["id"]) <= 0
    rate = d["rate"] * np.where(sig, scale_sig, scale_bkg)
    n_obs = np.bincount(idx, weights=rate, minlength=len(channels))          # Asimov data = S + B
    cols = [(np.log([_kappa(v)[0] for v in vals]), np.log([_kappa(v)[1] for v in vals])) for _, _, vals in d["nus"]]

    def nll(theta, mu):
        fac = np.ones(len(rate))
        for t, (ll, lh) in zip(theta, cols):
            fac = fac * np.exp(np.where(t > 0, t * lh, -t * ll))
        m = np.bincount(idx, weights=rate * fac * np.where(sig, mu, 1.0), minlength=len(channels))
        return float(np.sum(m - n_obs * np.log(np.maximum(m, 1e-300))) + 0.5 * np.sum(np.square(theta)))

    th0 = np.zeros(len(cols))
    nll1 = nll(th0, 1.0)
    nll0 = nll(th0, 0.0) if (stat_only or not cols) else _minimize(lambda t: nll(t, 0.0), th0)
    return float(np.sqrt(max(0.0, 2.0 * (nll0 - nll1))))


def _write_scaled(card, out, scale_sig, scale_bkg, stat_only):
    ids = parsed(card)["id"]
    factors = np.where(np.array(ids) <= 0, scale_sig, scale_bkg)
    obs_s = per_bin_s_b(card, scale_sig, scale_bkg)
    with open(card) as f, open(out, "w") as fo:
        for line in f:
            t = line.split()
            if t and t[0] == "rate":
                fo.write("rate         " + " ".join(f"{float(v) * k:.8g}" for v, k in zip(t[1:], factors)) + "\n")
            elif t and t[0] == "observation":
                bins = parsed(card)["bins"]
                fo.write("observation  " + " ".join(f"{sum(obs_s[b]):.8g}" for b in bins) + "\n")
            elif stat_only and len(t) >= 2 and t[1] in ("lnN", "lnU", "autoMCStats"):
                continue
            elif stat_only and t and t[0] == "kmax":
                fo.write("kmax *\n")
            else:
                fo.write(line)


def combine_z(card, scale_sig, scale_bkg, stat_only=False) -> float:
    """Combine Asimov significance of the scaled card; nan if no fit converges."""
    tmp = tempfile.mkdtemp(prefix="scan_")
    try:
        _write_scaled(card, os.path.join(tmp, "card.txt"), scale_sig, scale_bkg, stat_only)
        subprocess.run("text2workspace.py card.txt -o ws.root", shell=True, cwd=tmp, capture_output=True, text=True)
        if not os.path.exists(os.path.join(tmp, "ws.root")):
            return float("nan")
        for opts in ("", "--cminDefaultMinimizerStrategy 0",
                     "--robustFit 1 --stepSize 0.05 --setRobustFitTolerance 0.01"):
            res = subprocess.run(f"combine -M Significance ws.root -t -1 --expectSignal=1 {opts}",
                                 shell=True, cwd=tmp, capture_output=True, text=True)
            m = re.search(r"Significance:\s*([-+]?[0-9.]+(?:[eE][-+]?\d+)?)", res.stdout)
            if m and float(m.group(1)) > 0:
                return float(m.group(1))
        return float("nan")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class Engine:
    """Significance evaluation with Combine (if available), Python fallback and an on-disk cache."""

    VERSION = "v2"

    def __init__(self, cache_file: str | Path, use_combine: bool = True, fallback: bool = True):
        self.use_combine = use_combine and bool(shutil.which("combine")) and bool(shutil.which("text2workspace.py"))
        if use_combine and not self.use_combine:
            print("WARNING: combine / text2workspace.py not in PATH (Combine environment not active?): "
                  "using the Python replica of the likelihood.")
        self.fallback = fallback or not self.use_combine
        self.cache_file = Path(cache_file)
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache = json.loads(self.cache_file.read_text()) if self.cache_file.exists() else {}
        self._lock = threading.Lock()
        self._digest: dict = {}

    def _key(self, card, s_sig, s_bkg, stat_only):
        if card not in self._digest:
            self._digest[card] = hashlib.sha1(open(card, "rb").read()).hexdigest()[:12]
        return f"{self.VERSION}|{self._digest[card]}|{s_sig:.9g}|{s_bkg:.9g}|{int(stat_only)}"

    def z(self, card, scale_sig: float, scale_bkg: float | None = None, stat_only: bool = False):
        """(Z, source) with source 'combine' | 'replica' | 'none'."""
        card = str(card)
        scale_bkg = scale_sig if scale_bkg is None else scale_bkg
        key = self._key(card, scale_sig, scale_bkg, stat_only)
        with self._lock:
            if key in self.cache:
                return tuple(self.cache[key])
        z, src = float("nan"), "none"
        if self.use_combine:
            z, src = combine_z(card, scale_sig, scale_bkg, stat_only), "combine"
        if not (z > 0) and self.fallback:
            try:
                z, src = replica_z(card, scale_sig, scale_bkg, stat_only), "replica"
            except Exception as e:                   # noqa: BLE001 - report and continue
                print("   replica failed:", e)
        if not (z > 0):
            return float("nan"), "none"              # failed points are not cached: retried next time
        with self._lock:
            self.cache[key] = [z, src]
        return z, src

    def save(self):
        with self._lock:
            tmp = self.cache_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.cache))
            os.replace(tmp, self.cache_file)

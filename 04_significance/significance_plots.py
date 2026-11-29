"""Configuration loading, luminosity scans and plots shared by scan_nn.py and scan_cards.py."""
from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from significance_lib import Engine, analytic_curves, asimov, per_bin_s_b


def load_settings(path: str | Path | None) -> dict:
    path = Path(path) if path else Path(__file__).with_name("significance_config.json")
    cfg = json.loads(path.read_text())
    sc = cfg["luminosity_scan_ab"]
    cfg["lumis"] = np.linspace(sc["min"], sc["max"], int(sc["points"]))
    return cfg


class Scanner:
    """Significance curves of a card versus luminosity, with optional signal/background re-weighting."""

    def __init__(self, settings: dict, engine: Engine, jobs: int = 4, stat_curve: bool = True):
        self.s, self.engine, self.stat_curve = settings, engine, stat_curve
        self.pool = ThreadPoolExecutor(max_workers=max(1, jobs))

    def _scales(self, rw):
        L0 = self.s["luminosity_nominal_ab"]
        return [(rw["signal"] * L / L0, rw["background"] * L / L0) for L in self.s["lumis"]]

    def curve(self, card, rw, stat_only=False):
        res = list(self.pool.map(lambda sb: self.engine.z(card, sb[0], sb[1], stat_only), self._scales(rw)))
        self.engine.save()
        return res

    def analyse(self, card, rw: dict, channels: list[tuple[float, float]] | None = None) -> dict:
        """All curves and the values at the nominal luminosity for one (combined) card."""
        if channels is None:
            channels = list(per_bin_s_b(card).values())
        channels = [(S * rw["signal"], B * rw["background"]) for S, B in channels]
        ana, asi = analytic_curves(channels, self.s["lumis"], self.s["luminosity_nominal_ab"])
        return dict(
            card=str(card), comb=self.curve(card, rw), stat=self.curve(card, rw, True) if self.stat_curve else None,
            ana=ana, asi=asi,
            zc=self.engine.z(card, rw["signal"], rw["background"]),
            zs=self.engine.z(card, rw["signal"], rw["background"], True) if self.stat_curve else (float("nan"), "none"),
            z_asimov=float(np.sqrt(sum(asimov(S, B) ** 2 for S, B in channels))),
            z_s_sqrt_b=float(np.sqrt(sum(S ** 2 / B for S, B in channels if B > 0 and S > 0))),
            S=sum(S for S, _ in channels), B=sum(B for _, B in channels), n_channels=len(channels))

    def close(self):
        self.engine.save()
        self.pool.shutdown()


# ----------------------------------------------------------------------------------------------
# plots
# ----------------------------------------------------------------------------------------------
def _xy(lumis, vals):
    z = np.array([v[0] for v in vals], float)
    src = np.array([v[1] for v in vals])
    m = np.isfinite(z) & (z > 0)
    return lumis[m], z[m], src[m] == "combine"


def combine_line(ax, lumis, vals, marker=None, **kw):
    """Combine curve; points computed with the Python replica are drawn without marker."""
    x, y, is_combine = _xy(lumis, vals)
    line, = ax.plot(x, y, **kw)
    if marker:
        ax.plot(x[is_combine], y[is_combine], ls="none", marker=marker, color=line.get_color(), alpha=kw.get("alpha", 1))
    return int((~is_combine).sum())


def _lumi_markers(ax, settings):
    for x in settings["luminosity_markers_ab"]:
        ax.axvline(x, color="green", ls="-.", alpha=0.6 if x == settings["luminosity_nominal_ab"] else 0.45)


def plot_standard(path: Path, title: str, r: dict, settings: dict, parts: dict | None = None,
                  parts_colors: dict | None = None) -> None:
    """Combine, Combine without nuisances, S/sqrt(B) and Asimov versus luminosity."""
    lumis = settings["lumis"]
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    for name, vals in (parts or {}).items():
        combine_line(ax, lumis, vals, color=(parts_colors or {}).get(name), lw=1.3, ls=":", alpha=0.85,
                     label=f"Combine {name} only")
    combine_line(ax, lumis, r["comb"], marker="o", color="crimson", lw=2, label="Combine" + (" (combined)" if parts else ""))
    if r["stat"] is not None:
        combine_line(ax, lumis, r["stat"], color="darkorange", ls="-.", lw=2, label="Combine (no nuisances)")
    ax.plot(lumis, r["ana"], "--", color="royalblue", lw=2, label=r"$\sqrt{\sum_i S_i^2/B_i}$")
    ax.plot(lumis, r["asi"], "--", color="darkgreen", lw=2, marker="s", markevery=3, mfc="none", ms=7,
            label="Asimov (analytic)")
    _lumi_markers(ax, settings)
    ax.set_xlabel(r"Integrated luminosity [ab$^{-1}$]", fontsize=20)
    ax.set_ylabel(r"Expected significance [$\sigma$]", fontsize=20)
    ax.set_title(title, fontsize=20)
    ax.tick_params(labelsize=14)
    ax.legend(loc="lower right", fontsize=15)
    ax.grid(True, ls="--", alpha=0.7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_overlay(path: Path, title: str, curves: dict[str, list], settings: dict, combined: list | None = None,
                 colors: dict | None = None, log: bool = True) -> None:
    """Combine curves of several analyses/datasets (and their combination) on one canvas."""
    lumis = settings["lumis"]
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    allv = []
    if combined is not None:
        combine_line(ax, lumis, combined, color="crimson", lw=6.5, alpha=0.55, label="Combined")
        allv += [v[0] for v in combined if v[0] > 0]
    for name, vals in curves.items():
        combine_line(ax, lumis, vals, marker="o", color=(colors or {}).get(name), lw=2.4, label=name)
        allv += [v[0] for v in vals if v[0] > 0]
    if not allv:
        plt.close(fig)
        return
    for s in (3, 5):
        if max(allv) > 0.5 * s:
            ax.axhline(s, color="0.35", ls=":", lw=1.6)
            ax.text(lumis[-1], s, rf"${s}\sigma$", ha="right", va="bottom", fontsize=15, color="0.25")
    L0 = settings["luminosity_nominal_ab"]
    ax.axvline(L0, color="green", ls="-.", alpha=0.6)
    ax.text(L0, 0.02, rf" {L0:g} ab$^{{-1}}$", transform=ax.get_xaxis_transform(), color="green", fontsize=14)
    if log:
        ax.set_yscale("log")
        late = [v for v in allv if v > 0]
        positive_late = [v[0] for vals in curves.values() for v in vals[1:] if v[0] > 0] or late
        ax.set_ylim(10 ** np.floor(np.log10(min(positive_late))), 10 ** (np.ceil(np.log10(max(allv))) + 0.15))
    ax.set_xlim(0, lumis[-1] * 1.01)
    ax.set_xlabel(r"Integrated luminosity [ab$^{-1}$]", fontsize=20)
    ax.set_ylabel(r"Expected significance [$\sigma$]", fontsize=20)
    ax.set_title(title, fontsize=20)
    ax.tick_params(labelsize=15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=15, frameon=False)
    ax.grid(True, which="both", ls="--", alpha=0.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def curve_rows(settings: dict, r: dict, **extra) -> list[dict]:
    """One row per luminosity point with every estimate (to redo the plots elsewhere)."""
    rows = []
    for i, L in enumerate(settings["lumis"]):
        row = dict(extra, luminosity_ab=float(L), Z_combine=r["comb"][i][0], combine_source=r["comb"][i][1],
                   Z_sqrt_sum_S2_over_B=r["ana"][i], Z_asimov=r["asi"][i])
        if r["stat"] is not None:
            row["Z_combine_no_nuisances"] = r["stat"][i][0]
        rows.append(row)
    return rows


def summary_row(r: dict, **extra) -> dict:
    return dict(extra, S=r["S"], B=r["B"], n_channels=r["n_channels"], Z_combine=r["zc"][0],
                combine_source=r["zc"][1], Z_combine_no_nuisances=r["zs"][0], Z_asimov=r["z_asimov"],
                Z_sqrt_sum_S2_over_B=r["z_s_sqrt_b"], replica_points=sum(1 for _, s in r["comb"] if s == "replica"))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)

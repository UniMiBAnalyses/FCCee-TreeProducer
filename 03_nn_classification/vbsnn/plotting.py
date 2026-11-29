"""
Plots of training histories and evaluation records.

Every plot is also accompanied by the numbers it shows (CSV / NPZ), so that the
figures can be restyled without rerunning anything.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc as sk_auc

from . import metrics
from .inference import export_scores, record_yield_weights, score_columns

DPI = 200


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _clean(name: str) -> str:
    return name.replace("+", "_").replace(" ", "_")


# ----------------------------------------------------------------------------------------------
# confusion matrices
# ----------------------------------------------------------------------------------------------
def plot_confusion(y_true, y_pred, names: Sequence[str], w_phys, path: Path, info: str = "") -> None:
    """Two panels: normalised by true class (efficiency) and by predicted class (purity)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(names)
    cm = metrics.weighted_cm(y_true, y_pred, n, w_phys)
    raw = metrics.weighted_cm(y_true, y_pred, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        eff = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
        pur = np.nan_to_num(cm / cm.sum(axis=0, keepdims=True))
    np.savez_compressed(path.with_suffix(".npz"), yields=cm, n_mc=raw, efficiency=eff, purity=pur,
                        class_names=np.asarray(names, dtype="U"), info=info)

    rows = [f"{names[i]}\nraw = {int(raw[i].sum())}\nphys = {cm[i].sum():.1f}" for i in range(n)]
    cols = [f"{names[i]}\nraw = {int(raw[:, i].sum())}\nphys = {cm[:, i].sum():.1f}" for i in range(n)]
    fig, axes = plt.subplots(1, 2, figsize=(10 + 2.4 * n, 4.5 + 1.1 * n))
    for ax, mat, title in ((axes[0], eff, "True class normalised\n(efficiency, rows = 1)"),
                           (axes[1], pur, "Predicted class normalised\n(purity, columns = 1)")):
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=11,
                        color="white" if mat[i, j] > 0.6 else "black")
        ax.set_xticks(range(n), cols, rotation=45, ha="right", fontsize=10)
        ax.set_yticks(range(n), rows, fontsize=10)
        ax.set_xlabel("Predicted label", fontweight="bold")
        ax.set_ylabel("True label", fontweight="bold")
        ax.set_title(title + (f"\n{info}" if info else ""), fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, path)


# ----------------------------------------------------------------------------------------------
# ROC
# ----------------------------------------------------------------------------------------------
def plot_roc(curves: dict[str, tuple], path: Path, title: str) -> None:
    """curves: label -> (y_true, score, weight)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    store = {}
    for label, (y, s, w) in curves.items():
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, thr = metrics.roc_points(y, s, w)
        auc = float(sk_auc(fpr, tpr))
        ax.plot(fpr, tpr, label=f"{label} (AUC = {auc:.3f})")
        store[f"{_clean(label)}_fpr"], store[f"{_clean(label)}_tpr"], store[f"{_clean(label)}_thr"] = fpr, tpr, thr
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate", fontsize=14)
    ax.set_ylabel("True positive rate", fontsize=14)
    ax.set_title(title, fontsize=15)
    ax.legend(loc="lower right", fontsize=10)
    _save(fig, path)
    np.savez_compressed(path.with_suffix(".npz"), **store)


# ----------------------------------------------------------------------------------------------
# score distributions
# ----------------------------------------------------------------------------------------------
def plot_binary_distributions(y_sb, score, w, out_dir: Path, bins: int = 50, threshold: float | None = None) -> None:
    """Weighted S/B score distributions (stacked and overlaid, linear and log scale), with the cascade threshold."""
    edges = np.linspace(0, 1, bins + 1)
    centres, width = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
    s, b = y_sb == 1, y_sb == 0
    hs, _ = np.histogram(score[s], edges, weights=w[s])
    hb, _ = np.histogram(score[b], edges, weights=w[b])

    def vline(ax):
        if threshold is not None:
            ax.axvline(threshold, color="gray", ls=":", label=f"threshold {threshold:g}")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist([score[b], score[s]], edges, weights=[w[b], w[s]], stacked=True, color=["tab:blue", "tab:red"],
            label=["Background", "Signal"], edgecolor="black", linewidth=0.4)
    vline(ax)
    ax.set(xlabel="Signal score", ylabel="Expected events", title="Stacked score distribution")
    ax.legend()
    _save(fig, out_dir / "sb_score_stacked.png")

    for log in (False, True):
        fig, ax = plt.subplots(figsize=(10, 6))
        for m, c, lab in ((b, "tab:blue", "Background"), (s, "tab:red", "Signal")):
            ax.hist(score[m], edges, weights=w[m], histtype="step", color=c, lw=2, label=lab)
        vline(ax)
        if log:
            ax.set_yscale("log")
        ax.set(xlabel="Signal score", ylabel="Expected events", title="Score distribution")
        ax.legend()
        _save(fig, out_dir / f"sb_score_overlay{'_log' if log else ''}.png")

    tot = hs + hb
    with np.errstate(invalid="ignore", divide="ignore"):
        fs, fb = np.nan_to_num(hs / tot), np.nan_to_num(hb / tot)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(centres, fb, width=width, color="tab:blue", label="Background fraction")
    ax.bar(centres, fs, bottom=fb, width=width, color="tab:red", label="Signal fraction")
    ax.set(xlabel="Signal score", ylabel="Fraction in bin", ylim=(0, 1.05), title="Purity per bin")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    _save(fig, out_dir / "sb_score_purity_per_bin.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    for m, c, lab in ((b, "tab:blue", "Background"), (s, "tab:red", "Signal")):
        ax.hist(score[m], edges, weights=w[m] / w[m].sum() if w[m].sum() > 0 else w[m],
                histtype="step", color=c, lw=2, label=lab)
    vline(ax)
    ax.set(xlabel="Signal score", ylabel="Fraction of events", title="Normalised shapes")
    ax.legend()
    _save(fig, out_dir / "sb_score_shapes.png")


def plot_score_by_class(score, y_class, names, w, path: Path, xlabel: str, bins: int = 50, log: bool = True) -> None:
    """Normalised distribution of one score for every true class."""
    edges = np.linspace(0, 1, bins + 1)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(names), 2)))
    for c, name in enumerate(names):
        m = y_class == c
        if not m.any() or w[m].sum() <= 0:
            continue
        ax.hist(score[m], edges, weights=w[m] / w[m].sum(), histtype="step", lw=2, color=colors[c], label=name)
    if log:
        ax.set_yscale("log")
    ax.set(xlabel=xlabel, ylabel="Fraction of events", title=f"{xlabel} by true class")
    ax.legend(fontsize=9)
    _save(fig, path)


# ----------------------------------------------------------------------------------------------
# prediction composition (cascade regions)
# ----------------------------------------------------------------------------------------------
def plot_prediction_composition(y_true, y_pred, names: Sequence[str], w, out_dir: Path, prefix: str,
                                bkg_label: str | None, title: str = "") -> None:
    """For every true signal class, the weighted fractions of the predicted classes."""
    n = len(names)
    cm = metrics.weighted_cm(y_true, y_pred, n, w)
    raw = metrics.weighted_cm(y_true, y_pred, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        row_norm = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
    sig_idx = [i for i, nm in enumerate(names) if nm != bkg_label]
    colors = plt.cm.tab10(np.linspace(0, 1, max(n, 2)))
    x = np.arange(n)

    for i in sig_idx:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(x, cm[i], color=colors[i], edgecolor="black", width=0.5)
        for j, h in enumerate(cm[i]):
            if h > 0:
                ax.text(j, h, f"{h:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.text(0.02, 0.96, f"True {names[i]}: raw = {int(raw[i].sum())}, phys = {cm[i].sum():.1f}",
                transform=ax.transAxes, va="top", bbox=dict(facecolor="white", alpha=0.7, boxstyle="round"))
        ax.set_xticks(x, names, rotation=45, ha="right")
        ax.set(xlabel="Predicted label", ylabel="Expected events",
               title=f"True {names[i]} events in the predicted classes\n{title}")
        _save(fig, out_dir / f"{prefix}_true_{_clean(names[i])}.png")

    fig, ax = plt.subplots(figsize=(12, 7))
    bottom = np.zeros(n)
    for i in sig_idx:
        ax.bar(x, cm[i], bottom=bottom, color=colors[i], edgecolor="black", lw=0.5, width=0.55, label=f"True {names[i]}")
        bottom += cm[i]
    ax.set_xticks(x, names, rotation=45, ha="right")
    ax.set(xlabel="Predicted label", ylabel="Expected events", title=f"Signal events in the predicted classes\n{title}")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    _save(fig, out_dir / f"{prefix}_stacked_absolute.png")

    fig, ax = plt.subplots(figsize=(12, 7))
    xs = np.arange(len(sig_idx))
    bottom = np.zeros(len(sig_idx))
    for j in range(n):
        frac = row_norm[sig_idx, j]
        ax.bar(xs, frac, bottom=bottom, color=colors[j], edgecolor="black", lw=0.5, width=0.55, label=f"Predicted {names[j]}")
        bottom += frac
    ax.set_xticks(xs, [names[i] for i in sig_idx], rotation=45, ha="right")
    ax.set(xlabel="True label", ylabel="Fraction of events", ylim=(0, 1.05), title=f"Predicted labels per true class\n{title}")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    _save(fig, out_dir / f"{prefix}_stacked_normalized.png")

    fig, ax = plt.subplots(figsize=(12, 7))
    for i in sig_idx:
        ax.stairs(row_norm[i], np.arange(n + 1) - 0.5, lw=2.2, color=colors[i], label=f"True {names[i]} ({cm[i].sum():.1f})")
    ax.set_xticks(x, names, rotation=45, ha="right")
    ax.set(xlabel="Predicted label", ylabel="Fraction of events", title=f"Migration of the true classes\n{title}")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    _save(fig, out_dir / f"{prefix}_overlay_normalized.png")


# ----------------------------------------------------------------------------------------------
# threshold scans, feature ranking, overtraining
# ----------------------------------------------------------------------------------------------
def plot_threshold_scan(df: pd.DataFrame, path: Path, title: str, current: float | None = None) -> None:
    """Signal efficiency, background rejection and purity versus the score threshold (plot + CSV)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(df["threshold"], df["signal_efficiency"], label="Signal efficiency")
    ax.plot(df["threshold"], df["bkg_rejection"], label="Background rejection")
    ax.plot(df["threshold"], df["purity"], "--", label="Purity")
    if current is not None:
        ax.axvline(current, color="gray", ls=":", label=f"Selected threshold ({current:g})")
    ax.set(xlabel="Threshold", ylabel="Value", ylim=(0, 1.02), title=title)
    ax.legend()
    _save(fig, path)


def plot_feature_ranking(df: pd.DataFrame, path: Path, top: int = 25) -> None:
    """Bar chart of the univariate discriminating power of the input features (plot + CSV)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=False)
    d = df.head(top)
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(d) + 2))
    ax.barh(np.arange(len(d)), d["max_discriminating_power"], color="tab:purple")
    ax.set_yticks(np.arange(len(d)), d["feature"])
    ax.invert_yaxis()
    ax.set(xlabel="max |AUC - 0.5| (single feature)", title=f"Univariate feature ranking (top {len(d)})")
    _save(fig, path)


def plot_overtraining(train: dict, test: dict, out_dir: Path, bins: int = 40) -> None:
    getters = {name: (lambda r, n=name: score_columns(r)[n]) for name in score_columns(test)}
    ks = metrics.overtraining_ks(train, test, getters)
    out_dir.mkdir(parents=True, exist_ok=True)
    ks.to_csv(out_dir / "ks_train_vs_test.csv", index=False)
    edges = np.linspace(0, 1, bins + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(test["class_names"]), 2)))
    for name, get in getters.items():
        fig, ax = plt.subplots(figsize=(10, 6))
        for c, cname in enumerate(test["class_names"]):
            a, b = get(train)[train["y_class"] == c], get(test)[test["y_class"] == c]
            if len(a) < 2 or len(b) < 2:
                continue
            ha, _ = np.histogram(a, edges, density=True)
            hb, _ = np.histogram(b, edges, density=True)
            p = ks[(ks.score == name) & (ks.true_class == cname)].p_value.iloc[0]
            ax.stairs(ha, edges, color=colors[c], lw=1.5)
            ax.plot(centres, hb, "o", ms=3.5, color=colors[c], label=f"{cname} (KS p = {p:.3f})")
        ax.set_yscale("log")
        ax.set(xlabel=name, ylabel="Density", title=f"{name}: train (line) vs test (points)")
        ax.legend(fontsize=9)
        _save(fig, out_dir / f"overtraining_{_clean(name)}.png")


# ----------------------------------------------------------------------------------------------
# training history
# ----------------------------------------------------------------------------------------------
def plot_training(net_dir: Path, class_names: Sequence[str] | None = None) -> None:
    """Loss, metrics and learning rate versus epoch from history.csv (or history_live.csv)."""
    net_dir = Path(net_dir)
    hist_file = net_dir / "history.csv"
    if not hist_file.exists():
        hist_file = net_dir / "history_live.csv"
    if not hist_file.exists():
        return
    h = pd.read_csv(hist_file)
    epoch = h["epoch"] + (1 if hist_file.name == "history_live.csv" else 0)
    out = net_dir / "plots"
    metrics = sorted({c[4:] if c.startswith("val_") else c for c in h.columns if c not in ("epoch", "lr", "learning_rate")})
    for m in metrics:
        fig, ax = plt.subplots(figsize=(8, 5))
        if m in h:
            ax.plot(epoch, h[m], label=f"train {m}")
        if f"val_{m}" in h:
            ax.plot(epoch, h[f"val_{m}"], "--", label=f"validation {m}")
        if m == "loss":
            ax.set_yscale("log")
        ax.set(xlabel="Epoch", ylabel=m, title=m)
        ax.legend()
        _save(fig, out / f"history_{m}.png")
    lr_col = "lr" if "lr" in h else ("learning_rate" if "learning_rate" in h else None)
    if lr_col:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epoch, h[lr_col])
        ax.set(xlabel="Epoch", ylabel="Learning rate", yscale="log", title="Learning rate per epoch")
        _save(fig, out / "lr_per_epoch.png")
    if (net_dir / "lr_per_batch.npy").exists():
        lr = np.load(net_dir / "lr_per_batch.npy")
        if lr.size:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(lr, lw=1)
            ax.set(xlabel="Training step", ylabel="Learning rate", yscale="log", title="Learning rate per batch")
            _save(fig, out / "lr_per_batch.png")
    cm_file = net_dir / "val_confusion_per_epoch.npz"
    if cm_file.exists():
        with np.load(cm_file) as f:
            epochs, mats = f["epochs"], f["matrices"]
        n = mats.shape[1]
        names = list(class_names or [])[:n] if class_names and len(class_names) >= n else [str(i) for i in range(n)]
        with np.errstate(invalid="ignore", divide="ignore"):
            eff = np.nan_to_num(mats / mats.sum(axis=2, keepdims=True))
            pur = np.nan_to_num(mats / mats.sum(axis=1, keepdims=True))
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for i in range(n):
            axes[0].plot(epochs, eff[:, i, i], label=names[i])
            axes[1].plot(epochs, pur[:, i, i], label=names[i])
        axes[0].set(xlabel="Epoch", ylabel="Efficiency (validation)", ylim=(0, 1.02))
        axes[1].set(xlabel="Epoch", ylabel="Purity (validation)", ylim=(0, 1.02))
        axes[1].legend()
        _save(fig, out / "val_efficiency_purity_per_epoch.png")


# ----------------------------------------------------------------------------------------------
# full evaluation of one record
# ----------------------------------------------------------------------------------------------
def evaluate_record(rec: dict, out_dir: str | Path, bins: int = 50, scan_points: int = 300,
                    report_thresholds: Sequence[float] = (0.5, 0.85, 0.95), export: bool = True) -> dict:
    """Every plot, table and summary number of one evaluation record."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w = record_yield_weights(rec)
    names, sig_names = rec["class_names"], rec["signal_names"]
    thr = rec["sb_threshold"]
    summary: dict = {"sample": rec["sample_name"], "subset": rec["subset"], "n_events": int(len(w)),
                     "phys_norm_events": rec["phys_norm_events"], "luminosity_pb": rec["luminosity_pb"],
                     "total_yield": {c: float(w[rec["y_class"] == i].sum()) for i, c in enumerate(names)}}
    report = [f"Evaluation of {rec['sample_name']} ({rec['subset']}), {len(w)} events, "
              f"yields at L = {rec['luminosity_pb'] / 1e6:g} ab^-1 (N = {rec['phys_norm_events']})"]

    if export:
        export_scores(rec, out / "scores", bins)

    # ---- sb network ----
    if rec["sb_scores"] is not None:
        d = out / "sb"
        s, y = rec["sb_scores"], rec["y_sb"]
        plot_confusion(y, (s >= thr).astype(int), ["Background", "Signal"], w, d / "confusion_sb.png", f"score >= {thr:g}")
        plot_roc({"Signal vs background": (y, s, w)}, d / "roc_sb.png", "ROC - sb network")
        plot_binary_distributions(y, s, w, d, bins, thr)
        plot_score_by_class(s, rec["y_class"], names, w, d / "sb_score_by_class.png", "Signal score", bins)
        scan = metrics.threshold_scan(y, s, w, scan_points)
        plot_threshold_scan(scan, d / "threshold_scan_sb.png", "Threshold scan - sb network", thr)
        summary["sb_auc"] = metrics.safe_auc(y, s, w)
        report.append(f"\n[sb] ROC AUC = {summary['sb_auc']:.4f}")
        for t in sorted(set(report_thresholds) | {thr}):
            r = scan.iloc[(scan.threshold - t).abs().idxmin()]
            report.append(f"  score >= {t:.3f}: eff_S = {r.signal_efficiency:.3f}, rej_B = {r.bkg_rejection:.3f}, "
                          f"purity = {r.purity:.3f}, S = {r.signal_yield:.2f}, B = {r.bkg_yield:.2f}")

    # ---- multi network ----
    if rec["probs"] is not None:
        d = out / "multi"
        p = rec["probs"]
        with_bkg = rec["multi_has_bkg_output"]
        out_names = sig_names + ([names[-1]] if with_bkg else [])
        mask = np.ones(len(w), bool) if with_bkg else rec["y_sb"] == 1      # no label for background otherwise
        yt = rec["y_class"][mask]
        plot_confusion(yt, rec["class_native"][mask], out_names, w[mask], d / "confusion_multi_native.png",
                       "native decision (argmax)" + ("" if with_bkg else ", true signal events only"))
        plot_roc({nm: ((yt == j).astype(int), p[mask, j], w[mask]) for j, nm in enumerate(out_names)},
                 d / "roc_multi.png", "ROC one-vs-rest - multi network")
        for j, nm in enumerate(out_names):
            plot_score_by_class(p[:, j], rec["y_class"], names, w, d / f"prob_{_clean(nm)}_by_class.png", f"P({nm})", bins)
            scan = metrics.threshold_scan((yt == j).astype(int), p[mask, j], w[mask], scan_points)
            plot_threshold_scan(scan, d / f"threshold_scan_{_clean(nm)}.png", f"Threshold scan - P({nm}) one-vs-rest")
        summary["multi_auc"] = {nm: metrics.safe_auc((yt == j).astype(int), p[mask, j], w[mask]) for j, nm in enumerate(out_names)}
        pe = metrics.purity_efficiency(yt, rec["class_native"][mask], len(out_names), w[mask], out_names)
        pe.to_csv(d / "purity_efficiency_native.csv", index=False)
        report.append("\n[multi] native decision (AUC one-vs-rest):")
        for _, r in pe.iterrows():
            report.append(f"  {r['class']:>10s}: AUC = {summary['multi_auc'][r['class']]:.4f}, "
                          f"eff = {r.efficiency:.3f}, purity = {r.purity:.3f}, predicted yield = {r.predicted_yield:.2f}")

    # ---- cascade (= signal regions) ----
    if rec["class_final"] is not None and rec["probs"] is not None:
        d = out / "cascade"
        info = f"cascade, sb score >= {thr:g}" if rec["apply_sb_cut"] else "multi network only"
        plot_confusion(rec["y_class"], rec["class_final"], names, w, d / "confusion_cascade.png", info)
        plot_prediction_composition(rec["y_class"], rec["class_final"], names, w, d, "composition", names[-1], info)
        metrics.region_table(rec, w).to_csv(d / "region_yields.csv")
        pe = metrics.purity_efficiency(rec["y_class"], rec["class_final"], len(names), w, names)
        pe.to_csv(d / "purity_efficiency_cascade.csv", index=False)
        report.append(f"\n[cascade] {info}:")
        for _, r in pe.iterrows():
            report.append(f"  {r['class']:>10s}: eff = {r.efficiency:.3f}, purity = {r.purity:.3f}, "
                          f"predicted yield = {r.predicted_yield:.2f}")
        summary["cascade"] = pe.to_dict(orient="records")

    (out / "report.txt").write_text("\n".join(report) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\n".join(report))
    return summary

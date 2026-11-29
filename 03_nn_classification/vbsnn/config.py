r"""
Run configuration.

A run is described by one JSON file (see ``configs/``). Every key that is not
given in the file takes the default below, so a configuration only needs to
contain what differs from the defaults. Single values can also be changed from
the command line with ``--set key.subkey=value`` (value parsed as JSON).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

NETWORK_DEFAULTS: dict[str, Any] = {
    # "train": train the network; "load": use an already trained .keras model
    "mode": "train",
    "model_path": None,            # load mode: .keras file
    "scaler_path": None,           # load mode: scaler.pkl (StandardScaler or legacy Preprocessor pickle)
    # Input variables: every flat numeric branch of the input, minus the label and weight
    # branches, minus dataset.exclude_branches, minus these (patterns, e.g. "pdg*", "*_raw").
    "exclude_branches": [],

    # architecture
    "hidden_layers": [256, 128],
    "normalization": "layer",      # "layer" | "batch" | "none"
    "dropout": 0.0,                # 0 disables dropout
    "l2": 1e-4,                    # kernel L2 regularisation (0 disables)
    "use_residual": False,         # residual block after every other hidden layer (multi only in the thesis)

    # loss
    "loss": {"type": "crossentropy", "focal_gamma": 2.0, "focal_alpha": 0.25},   # type: "crossentropy" | "focal"

    # optimisation
    "optimizer": {
        "type": "AdamW",           # "AdamW" | "Adam" | "SGD"
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,      # AdamW only
        "sgd_momentum": 0.9,
        "global_clipnorm": 4.0,
        "gradient_accumulation_steps": 1,
    },
    "scheduler": {
        # "ReduceLROnPlateau" | "CosineAnnealing" | "OneCycle" | "StepLR" | "WarmupCosine" | "none"
        "type": "ReduceLROnPlateau",
        "plateau_factor": 0.5,
        "plateau_patience": 20,
        "min_lr": 1e-7,
        "step_period": 20,
        "step_gamma": 0.1,
        "one_cycle_max_lr": 1e-3,
        "warmup_steps": 1000,
    },
    "batch_size": 256,
    "epochs": 200,
    "early_stopping_patience": 200,
    "checkpoint_monitor": None,    # default: val_pr_auc (sb) / val_loss (multi)
    "checkpoint_mode": None,       # default: max for *auc, min otherwise
    "bootstrap": False,            # resample every training class to the size of the largest one

    # event weights used in the loss
    "weights": {
        "normalization": {"mode": "per_class", "alpha": 0.5},     # see data.normalize_weights
        # sb only: equalise the VBS channels inside the signal class before the S/B normalisation
        "balance_signal_channels": {"enabled": False, "mode": "per_class_sublinear", "alpha": 0.3},
        # sb only: replace the weights with class weights N/(2 N_class) (signal times signal_multiplier)
        "class_weight": {"enabled": False, "signal_multiplier": 1.0},
        # multi only: extra factor per class index, e.g. {"5": 2.5}
        "class_multipliers": None,
        "unit_mean": True,         # rescale training/validation weights to mean 1
        "validation": "raw",       # weights of the validation loss: "raw" (physical) | "training"
    },

    # multi only
    "include_background_class": False,
    "background_selection": {      # needs the sb network (trained in the same run or loaded)
        "enabled": True,
        "easy_fraction": 0.25,     # fraction of the selected background drawn at random from the full sb spectrum
        "sample_size": None,       # default: size of the most populated signal class
    },

    "confusion_matrix_every": 5,   # validation confusion matrix saved every N epochs (0 disables)
    "use_for_inference": "best",   # "best" (checkpoint) | "final" (end of training, best val_loss weights)
    "seed": 42,                    # weight initialisation / shuffling
}

DATASET_DEFAULTS: dict[str, Any] = {
    "name": "dataset",
    "output_dir": "runs/dataset",
    "input_files": [],
    "tree_name": "Events",
    "label_branch": "kind_events",
    "weight_branch": "Weight_weight",
    "chunk_size": 250000,
    "max_entries": None,
    # Branches never used as input variables (exact names or shell-style patterns such as
    # "pdg*" or "*_truth"). The label and weight branches are always excluded.
    "exclude_branches": [],

    "luminosity_pb": 10.8e6,       # 10.8 ab^-1
    # Physical yield of an event: w * L / N. N is the number of events of the sample
    # the event belongs to ("subset": the evaluated subset itself, i.e. an unbiased
    # estimate of the full-luminosity yields; "full": the whole input sample).
    "physics_weight_normalization": "subset",

    # Classes. "signals" is either an explicit list (class-index order = output order of the
    # multi network) or "auto": every code found in the input that is not a background code
    # (sorted by code, names from "process_names", default "sig<code>").
    "signals": "auto",             # or [{"code": -5, "name": "WW_H"}, ...]
    "process_names": {},           # {"-5": "WW_H", ...} names used by "auto"
    "background_codes": [1, 2],    # or "auto": every positive code
    "background_name": "bkg",
    "unlisted_codes": "background",   # codes neither signal nor background: "background" | "drop"
    "exclude_codes": [],           # codes removed from the input before anything else

    # Feature engineering: transformations chosen by (case-insensitive) branch-name prefixes or
    # exact names, so that any final state can be described without touching the code.
    "feature_engineering": {
        "angle_prefixes": ["phi"],             # -> sin, cos (appended at the end)
        "pid_prefixes": ["pdg"],               # PDG id -> charge, is_e, is_mu, is_tau
        "sqrt_prefixes": ["deta", "dr"],       # -> sqrt(|x|)
        "cos_prefixes": ["dphi"],              # -> cos(x)
        "momentum": {"prefixes": ["pt"], "names": ["neutrinos_pt"], "scale": 120.0},   # / (sqrt(s)/2)
        "mass": {"prefixes": ["m_", "mt_", "mt2"], "names": ["m", "neutrinos_m"], "scale": 240.0},   # / sqrt(s)
        # Missing values: NaN, +-inf and the sentinel values listed in missing_values. Events with
        # missing values get the extra input has_full_reco = 0 and the missing entries are replaced
        # by the column mean. "auto": done only if the training input contains missing values
        # (the choice is saved with the network and reused when it is applied); true | false.
        "missing_reconstruction": "auto",
        "missing_values": [],
    },

    "split": {
        "test_size": 0.2,
        "val_size": 0.1,
        "random_state": 42,
        "indices_file": None,      # reuse the split of a previous run (split_indices.npz)
    },

    "cascade": {
        "apply_sb_cut": True,      # False: the multi network alone defines the regions
        "threshold": 0.5,
    },

    "evaluation": {
        "subsets": ["train", "val", "test"],
        "save_test_features": True,   # needed for the univariate feature ranking
        "score_bins": 50,
        "threshold_scan_points": 300,
        "report_thresholds": [0.5, 0.85, 0.95],
    },

    "datacards": {
        "lumi_lnN": 1.001,
        "ew_lnN": None,            # [down, up] of the EW-scheme systematic, e.g. [0.9758, 1.0255]
        "auto_mc_stats": True,
        "region_prefix": "region_",
    },

    "networks": {},
}


def deep_update(base: dict, update: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_by_path(cfg: dict, assignment: str) -> None:
    """Apply 'a.b.c=value' (value parsed as JSON, plain string otherwise)."""
    path, _, raw = assignment.partition("=")
    if not path or not _:
        raise ValueError(f"--set expects key=value, got '{assignment}'")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    node = cfg
    keys = path.split(".")
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Read a dataset JSON, fill the defaults, apply the --set overrides and validate the result."""
    path = Path(path)
    user = json.loads(path.read_text())
    cfg = deep_update(DATASET_DEFAULTS, {k: v for k, v in user.items() if k != "networks"})
    cfg["networks"] = {}
    for name, net in user.get("networks", {}).items():
        if name not in ("sb", "multi"):
            raise ValueError(f"unknown network '{name}' (allowed: sb, multi)")
        cfg["networks"][name] = deep_update(NETWORK_DEFAULTS, net)
    for assignment in overrides or []:
        set_by_path(cfg, assignment)
        # networks added from the command line also get the defaults
        for name, net in cfg["networks"].items():
            cfg["networks"][name] = deep_update(NETWORK_DEFAULTS, net)
    cfg["_config_dir"] = str(path.resolve().parent)
    validate(cfg)
    return cfg


def resolve_path(cfg: dict, p: str | None) -> str | None:
    """Relative paths in the configuration are relative to the configuration file."""
    if p is None:
        return None
    q = Path(p)
    return str(q if q.is_absolute() else Path(cfg["_config_dir"]) / q)


def validate(cfg: dict) -> None:
    if cfg["signals"] != "auto":
        if not cfg["signals"]:
            raise ValueError("'signals' is empty (use \"auto\" to take them from the input)")
        names = [s["name"] for s in cfg["signals"]]
        if len(set(names)) != len(names) or cfg["background_name"] in names:
            raise ValueError(f"signal/background names must be unique: {names} + {cfg['background_name']}")
    if cfg["unlisted_codes"] not in ("background", "drop"):
        raise ValueError("unlisted_codes must be 'background' or 'drop'")
    for name, net in cfg["networks"].items():
        if net["mode"] not in ("train", "load"):
            raise ValueError(f"network '{name}': mode must be 'train' or 'load'")
        if net["mode"] == "load" and not (net["model_path"] and net["scaler_path"]):
            raise ValueError(f"network '{name}': load mode needs model_path and scaler_path")
        if net["normalization"] not in ("layer", "batch", "none"):
            raise ValueError(f"network '{name}': normalization must be layer/batch/none")
    multi = cfg["networks"].get("multi")
    if multi and multi["mode"] == "train" and multi["include_background_class"] \
            and multi["background_selection"]["enabled"] and "sb" not in cfg["networks"]:
        raise ValueError("multi.background_selection needs the 'sb' network (train or load it)")


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, indent=2))


class Labels:
    """
    Class bookkeeping: signal i -> class index i, background -> index n_signals.

    Built from the configuration and, when ``signals`` / ``background_codes`` are "auto",
    from the codes present in the input. The resolved classes are saved with the trained
    networks (labels.json) and reused when they are applied to other samples.
    """

    def __init__(self, signals: list[dict], background_codes: list[int], background_name: str):
        self.signal_codes = [int(s["code"]) for s in signals]
        self.signal_names = [str(s["name"]) for s in signals]
        self.background_codes = [int(c) for c in background_codes]
        self.background_name = background_name
        self.n_signals = len(self.signal_names)
        self.bkg_index = self.n_signals
        self.class_names = self.signal_names + [self.background_name]
        if self.n_signals == 0:
            raise ValueError("no signal class")

    # ---- construction ----
    @classmethod
    def from_config(cls, cfg: dict, kind=None) -> "Labels":
        import numpy as np
        present = sorted(int(c) for c in np.unique(kind)) if kind is not None else []
        bkg = cfg["background_codes"]
        if bkg == "auto":
            bkg = [c for c in present if c > 0]
        if cfg["signals"] == "auto":
            if kind is None:
                raise ValueError("signals = 'auto' needs the input labels")
            names = {int(k): v for k, v in cfg["process_names"].items()}
            signals = [{"code": c, "name": names.get(c, f"sig{c}".replace("-", "m"))}
                       for c in present if c not in bkg]
        else:
            signals = cfg["signals"]
        labels = cls(signals, bkg, cfg["background_name"])
        print(f"[labels] signals {dict(zip(labels.signal_names, labels.signal_codes))}, background codes {labels.background_codes}")
        return labels

    @classmethod
    def load(cls, path) -> "Labels":
        d = json.loads(Path(path).read_text())
        return cls(d["signals"], d["background_codes"], d["background_name"])

    def save(self, path) -> None:
        Path(path).write_text(json.dumps({
            "signals": [{"code": c, "name": n} for c, n in zip(self.signal_codes, self.signal_names)],
            "background_codes": self.background_codes, "background_name": self.background_name}, indent=1))

    # ---- per-event labels ----
    def class_index(self, kind):
        """Class index of each event (background and unlisted codes -> bkg_index)."""
        import numpy as np
        kind = np.asarray(kind).astype(int)
        out = np.full(len(kind), self.bkg_index, dtype=np.int64)
        for idx, code in enumerate(self.signal_codes):
            out[kind == code] = idx
        return out

    def is_signal(self, kind):
        import numpy as np
        return np.isin(np.asarray(kind).astype(int), self.signal_codes)

    def keep_mask(self, kind, cfg: dict):
        """Events kept: not in exclude_codes and, with unlisted_codes = 'drop', signal or background."""
        import numpy as np
        kind = np.asarray(kind).astype(int)
        keep = ~np.isin(kind, [int(c) for c in cfg["exclude_codes"]])
        unlisted = ~np.isin(kind, self.signal_codes + self.background_codes)
        if unlisted.any():
            codes = sorted(int(c) for c in np.unique(kind[unlisted & keep]))
            if codes:
                action = "dropped" if cfg["unlisted_codes"] == "drop" else "treated as background"
                print(f"[labels] codes {codes} are neither signal nor background: {action}")
            if cfg["unlisted_codes"] == "drop":
                keep &= ~unlisted
        return keep

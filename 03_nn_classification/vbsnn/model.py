"""Network architecture, optimiser, learning-rate schedules and training callbacks."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import keras
import numpy as np
from keras import layers
from sklearn.metrics import confusion_matrix

OUTPUT_NAME = {"sb": "sb_head", "multi": "process_head"}


# ----------------------------------------------------------------------------------------------
# architecture
# ----------------------------------------------------------------------------------------------
def _residual_block(x, units: int, prefix: str, use_layer_norm: bool):
    shortcut = x
    y = layers.Dense(units, name=f"{prefix}_dense1")(x)
    if use_layer_norm:
        y = layers.LayerNormalization(name=f"{prefix}_ln1")(y)
    y = layers.Activation("relu", name=f"{prefix}_act1")(y)
    y = layers.Dense(units, name=f"{prefix}_dense2")(y)
    if use_layer_norm:
        y = layers.LayerNormalization(name=f"{prefix}_ln2")(y)
    if int(shortcut.shape[-1]) != units:
        shortcut = layers.Dense(units, name=f"{prefix}_proj")(shortcut)
    out = layers.Add(name=f"{prefix}_add")([shortcut, y])
    return layers.Activation("relu", name=f"{prefix}_out_act")(out)


def build_model(kind: str, input_dim: int, n_outputs: int, net: dict) -> keras.Model:
    """MLP with a sigmoid output (kind='sb') or a softmax over n_outputs classes (kind='multi')."""
    reg = keras.regularizers.l2(net["l2"]) if net["l2"] and net["l2"] > 0 else None
    inputs = keras.Input(shape=(input_dim,), name="features")
    x = inputs
    for i, units in enumerate(net["hidden_layers"]):
        x = layers.Dense(units, kernel_regularizer=reg, name=f"dense_{i}")(x)
        if net["normalization"] == "batch":
            x = layers.BatchNormalization(name=f"bn_{i}")(x)
        elif net["normalization"] == "layer":
            x = layers.LayerNormalization(name=f"ln_{i}")(x)
        x = layers.Activation("relu", name=f"act_{i}")(x)
        if net["use_residual"] and i % 2 == 0:
            x = _residual_block(x, units, f"res_{i}", net["normalization"] == "layer")
        if net["dropout"] and net["dropout"] > 0:
            x = layers.Dropout(net["dropout"], name=f"dropout_{i}")(x)
    if kind == "sb":
        out = layers.Dense(1, activation="sigmoid", name=OUTPUT_NAME["sb"])(x)
    else:
        out = layers.Dense(n_outputs, activation="softmax", name=OUTPUT_NAME["multi"])(x)
    return keras.Model(inputs, out, name=f"vbs_{kind}")


# ----------------------------------------------------------------------------------------------
# learning rate
# ----------------------------------------------------------------------------------------------
@keras.saving.register_keras_serializable(package="vbsnn")
class WarmUpCosineDecay(keras.optimizers.schedules.LearningRateSchedule):
    """Linear warm-up to the base learning rate, then cosine decay to min_learning_rate."""

    def __init__(self, initial_learning_rate, decay_steps, warmup_steps=0, min_learning_rate=0.0, name=None):
        super().__init__()
        self.initial_learning_rate = float(initial_learning_rate)
        self.decay_steps = float(max(1, decay_steps))
        self.warmup_steps = float(max(0, warmup_steps))
        self.min_learning_rate = float(min_learning_rate)
        self.name = name

    def __call__(self, step):
        ops = keras.ops
        step = ops.cast(step, "float32")
        lo, hi = self.min_learning_rate, self.initial_learning_rate
        warm = lo + (hi - lo) * step / max(self.warmup_steps, 1.0) if self.warmup_steps > 0 else hi
        progress = ops.clip((step - self.warmup_steps) / max(self.decay_steps - self.warmup_steps, 1.0), 0.0, 1.0)
        cos = lo + (hi - lo) * 0.5 * (1.0 + ops.cos(math.pi * progress))
        return ops.where(step < self.warmup_steps, warm, cos)

    def get_config(self):
        return {"initial_learning_rate": self.initial_learning_rate, "decay_steps": self.decay_steps,
                "warmup_steps": self.warmup_steps, "min_learning_rate": self.min_learning_rate, "name": self.name}


def current_lr(optimizer) -> float:
    lr = optimizer.learning_rate
    if isinstance(lr, keras.optimizers.schedules.LearningRateSchedule):
        lr = lr(optimizer.iterations)
    return float(keras.ops.convert_to_numpy(lr))


def _epoch_schedule(sch: dict, base_lr: float, epochs: int):
    t = sch["type"]
    if t == "CosineAnnealing":
        lo = sch["min_lr"]
        return lambda e, lr=None: lo + (base_lr - lo) * 0.5 * (1 + np.cos(np.pi * e / max(epochs, 1)))
    if t == "OneCycle":
        top, half = sch["one_cycle_max_lr"], max(1, epochs // 2)

        def one_cycle(e, lr=None):
            if epochs <= 1:
                return top
            if e < half:
                return base_lr + (top - base_lr) * e / half
            return top * (1 - (e - half) / (epochs - half))
        return one_cycle
    if t == "StepLR":
        return lambda e, lr=None: base_lr * sch["step_gamma"] ** (e // sch["step_period"])
    return None


def build_optimizer(net: dict, steps_per_epoch: int):
    """Optimizer (AdamW, Adam, ...) with the learning-rate schedule of the network configuration."""
    opt_cfg, sch = net["optimizer"], net["scheduler"]
    lr = opt_cfg["learning_rate"]
    if sch["type"] == "WarmupCosine":
        total = steps_per_epoch * net["epochs"]
        lr = WarmUpCosineDecay(lr, decay_steps=max(total, 10 * sch["warmup_steps"], 1000),
                               warmup_steps=sch["warmup_steps"], min_learning_rate=sch["min_lr"])
    kw = {"learning_rate": lr, "global_clipnorm": opt_cfg["global_clipnorm"]}
    if opt_cfg["gradient_accumulation_steps"] > 1:
        kw["gradient_accumulation_steps"] = opt_cfg["gradient_accumulation_steps"]
    t = opt_cfg["type"]
    if t == "AdamW":
        return keras.optimizers.AdamW(weight_decay=opt_cfg["weight_decay"], epsilon=1e-8, **kw)
    if t == "Adam":
        return keras.optimizers.Adam(**kw)
    if t == "SGD":
        return keras.optimizers.SGD(momentum=opt_cfg["sgd_momentum"], **kw)
    raise ValueError(f"unknown optimizer '{t}'")


def build_loss(kind: str, net: dict):
    loss = net["loss"]
    focal = loss["type"] == "focal"
    if kind == "sb":
        return (keras.losses.BinaryFocalCrossentropy(gamma=loss["focal_gamma"], alpha=loss["focal_alpha"])
                if focal else keras.losses.BinaryCrossentropy())
    return (keras.losses.CategoricalFocalCrossentropy(gamma=loss["focal_gamma"], alpha=loss["focal_alpha"])
            if focal else keras.losses.CategoricalCrossentropy())


def build_metrics(kind: str):
    if kind == "sb":
        return [keras.metrics.BinaryAccuracy(name="accuracy"),
                keras.metrics.AUC(name="roc_auc", curve="ROC"),
                keras.metrics.AUC(name="pr_auc", curve="PR")]
    return [keras.metrics.CategoricalAccuracy(name="accuracy"),
            keras.metrics.AUC(name="roc_auc", curve="ROC", multi_label=True),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall")]


def compile_model(model: keras.Model, kind: str, net: dict, steps_per_epoch: int) -> None:
    # weighted_metrics only: the metrics use the same event weights as the loss
    model.compile(optimizer=build_optimizer(net, steps_per_epoch), loss=build_loss(kind, net),
                  weighted_metrics=build_metrics(kind))


# ----------------------------------------------------------------------------------------------
# callbacks
# ----------------------------------------------------------------------------------------------
class LearningRateLogger(keras.callbacks.Callback):
    """Learning rate after every batch (kept in memory) and in the epoch logs ('lr')."""

    def __init__(self):
        super().__init__()
        self.batch_lr: list[float] = []

    def on_train_batch_end(self, batch, logs=None):
        self.batch_lr.append(current_lr(self.model.optimizer))

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            logs["lr"] = current_lr(self.model.optimizer)


class ValidationConfusionMatrix(keras.callbacks.Callback):
    """Confusion matrix on the validation set (physical weights) every N epochs."""

    def __init__(self, kind: str, X_val, y_val_int, w_phys, every: int, threshold: float = 0.5):
        super().__init__()
        self.kind, self.X, self.y, self.w = kind, X_val, y_val_int, w_phys
        self.every, self.threshold = every, threshold
        self.n = 2 if kind == "sb" else None
        self.epochs: list[int] = []
        self.matrices: list[np.ndarray] = []

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.every:
            return
        p = self.model.predict(self.X, batch_size=4096, verbose=0)
        pred = (p.ravel() >= self.threshold).astype(int) if self.kind == "sb" else np.argmax(p, axis=1)
        n = self.n or p.shape[1]
        self.epochs.append(epoch + 1)
        self.matrices.append(confusion_matrix(self.y, pred, labels=list(range(n)), sample_weight=self.w))

    def save(self, path: Path) -> None:
        if self.matrices:
            np.savez_compressed(path, epochs=np.array(self.epochs), matrices=np.array(self.matrices),
                                threshold=self.threshold)


def build_callbacks(kind: str, net: dict, out_dir: Path, lr_logger: LearningRateLogger,
                    cm_callback: ValidationConfusionMatrix | None):
    monitor = net["checkpoint_monitor"] or ("val_pr_auc" if kind == "sb" else "val_loss")
    mode = net["checkpoint_mode"] or ("max" if "auc" in monitor or "acc" in monitor else "min")
    cbs = [lr_logger]                                    # first: puts 'lr' in the logs seen by the others
    sch, base_lr = net["scheduler"], net["optimizer"]["learning_rate"]
    if sch["type"] == "ReduceLROnPlateau":
        cbs.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=sch["plateau_factor"],
                                                     patience=sch["plateau_patience"], min_lr=sch["min_lr"], verbose=1))
    else:
        fn = _epoch_schedule(sch, base_lr, net["epochs"])
        if fn is not None:
            cbs.append(keras.callbacks.LearningRateScheduler(fn, verbose=0))
    cbs += [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=net["early_stopping_patience"],
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(str(out_dir / "best_model.keras"), monitor=monitor, mode=mode,
                                        save_best_only=True, verbose=0),
        keras.callbacks.ModelCheckpoint(str(out_dir / "best_model.weights.h5"), monitor=monitor, mode=mode,
                                        save_best_only=True, save_weights_only=True, verbose=0),
        keras.callbacks.CSVLogger(str(out_dir / "history_live.csv")),   # survives a killed job
    ]
    if cm_callback is not None:
        cbs.append(cm_callback)
    return cbs, monitor, mode


def save_history(history: keras.callbacks.History, path: Path) -> None:
    hist = history.history
    keys = list(hist)
    n = len(hist[keys[0]]) if keys else 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch"] + keys)
        for i in range(n):
            w.writerow([i + 1] + [float(hist[k][i]) for k in keys])

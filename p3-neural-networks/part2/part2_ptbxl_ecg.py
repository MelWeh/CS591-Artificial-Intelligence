"""
CS 591 Project 3 - Part 2: Multi-label ECG superclass classification on PTB-XL
Task : 12-lead, 10 s ECG (100 Hz -> 1000 samples x 12 leads)  ->  5 diagnostic superclasses
       NORM, MI, STTC, CD, HYP   (a record can have several labels -> multi-label)
Split: recommended by the dataset authors: folds 1-8 train, fold 9 validation, fold 10 test.
Models: (1) MLP baseline on the flattened raw signal  (2) 1D CNN (main model)
Study : the CNN trained with SGD, SGD + momentum and Adam at several learning rates
        (links Part 2 back to the hand-written optimizers of Part 1).

Data  : PTB-XL v1.0.3 (Wagner et al., Scientific Data 2020), https://physionet.org/content/ptb-xl/1.0.3/
        expected at <repo>/data/ptb-xl/ (folder that contains ptbxl_database.csv).
        The loading approach follows example_physionet.py, which ships with PTB-XL.

Usage (from the repo root, virtual environment active):
    python part2/part2_ptbxl_ecg.py                      # train MLP + CNN, evaluate on fold 10
    python part2/part2_ptbxl_ecg.py --evaluate-only      # re-evaluate the saved models, no training
    python part2/part2_ptbxl_ecg.py --optimizer-study    # SGD / SGD+momentum / Adam comparison
    python part2/part2_ptbxl_ecg.py --help               # all options
"""
import argparse
import ast
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, f1_score, multilabel_confusion_matrix

REPO = Path(__file__).resolve().parents[1]               # .../p3-neural-networks
DEFAULT_DATA = REPO / "data" / "ptb-xl"
CACHE = REPO / "data" / "ptbxl_100hz_cache.npz"         # ~1 GB, kept out of git and the zip
OUT_DIR = Path(__file__).resolve().parent / "results_part2"
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
SEED = 42


# ------------------------------------------------------------ STEP 1: labels
def build_labels(meta, scp):
    """Turn each record's scp_codes dict into a 5-dim 0/1 vector of superclasses."""
    diag = scp[scp.diagnostic == 1]                       # keep diagnostic statements only
    code_to_class = diag["diagnostic_class"].to_dict()    # e.g. 'IMI' -> 'MI'
    Y = np.zeros((len(meta), len(CLASSES)), dtype=np.float32)
    for i, codes in enumerate(meta["scp_codes"]):
        for code in codes:                                # keys = statement names
            cls = code_to_class.get(code)
            if cls in CLASSES:
                Y[i, CLASSES.index(cls)] = 1.0
    return Y


# --------------------------------------------------------- STEP 2: load data
def load_signals(meta, root):
    """Read every 100 Hz record with wfdb -> array (N, 1000, 12). Slow once, then cached."""
    import wfdb
    X = np.zeros((len(meta), 1000, 12), dtype=np.float32)
    for i, f in enumerate(meta["filename_lr"]):
        X[i] = wfdb.rdsamp(str(root / f))[0]
        if i % 2000 == 0:
            print(f"  loaded {i}/{len(meta)}")
    return X


def load_dataset(data_dir):
    csv = data_dir / "ptbxl_database.csv"
    if not csv.exists():
        raise SystemExit(f"Cannot find {csv}\nDownload PTB-XL as described in README.md "
                         f"or pass --data-dir <folder containing ptbxl_database.csv>.")
    meta = pd.read_csv(csv, index_col="ecg_id")
    meta["scp_codes"] = meta["scp_codes"].apply(ast.literal_eval)
    scp = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)
    Y = build_labels(meta, scp)
    keep = Y.sum(axis=1) > 0                              # drop records with no superclass label
    meta, Y = meta[keep], Y[keep]
    if CACHE.exists():
        X = np.load(CACHE)["X"]
        assert len(X) == len(meta), "cache does not match metadata - delete data/ptbxl_100hz_cache.npz"
    else:
        print("Reading WFDB files (a few minutes, only the first time)...")
        X = load_signals(meta, data_dir)
        np.savez_compressed(CACHE, X=X)
    return X, Y, meta["strat_fold"].values


def split_and_normalize(X, Y, folds):
    tr, va, te = folds <= 8, folds == 9, folds == 10
    mean = X[tr].mean(axis=(0, 1), keepdims=True)         # per-lead stats from TRAIN only
    std = X[tr].std(axis=(0, 1), keepdims=True) + 1e-8
    X = (X - mean) / std                                  # same numbers applied to val/test
    return (X[tr], Y[tr]), (X[va], Y[va]), (X[te], Y[te])


# ------------------------------------------------------------ STEP 3: models
def build_mlp(input_shape=(1000, 12), n_out=5):
    """Baseline: flatten the whole ECG -> two dense layers (no notion of time or shape)."""
    import tensorflow as tf
    L = tf.keras.layers
    return tf.keras.Sequential([
        L.Input(shape=input_shape), L.Flatten(),
        L.Dense(256, activation="relu"), L.Dropout(0.3),
        L.Dense(64, activation="relu"), L.Dropout(0.3),
        L.Dense(n_out, activation="sigmoid")], name="mlp_baseline")


def build_cnn(input_shape=(1000, 12), n_out=5):
    """Main model: stacked Conv1D blocks (conv -> BN -> ReLU -> pool), global pooling, sigmoid head."""
    import tensorflow as tf
    L = tf.keras.layers
    x_in = L.Input(shape=input_shape)
    x = x_in
    for filters, k in [(32, 15), (64, 11), (128, 7), (128, 5), (256, 3)]:
        x = L.Conv1D(filters, k, padding="same")(x)
        x = L.BatchNormalization()(x)
        x = L.Activation("relu")(x)
        x = L.MaxPooling1D(2)(x)
        x = L.Dropout(0.2)(x)
    x = L.GlobalAveragePooling1D()(x)                     # time-invariant summary
    x = L.Dense(64, activation="relu")(x)
    x = L.Dropout(0.3)(x)
    out = L.Dense(n_out, activation="sigmoid")(x)         # 5 independent probabilities
    return tf.keras.Model(x_in, out, name="cnn1d")


def make_optimizer(name, lr):
    """The three optimizers compared in the study."""
    import tensorflow as tf
    if name == "sgd":
        return tf.keras.optimizers.SGD(learning_rate=lr)                 # same rule as Part 1
    if name == "sgd_momentum":
        return tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    if name == "adam":
        return tf.keras.optimizers.Adam(learning_rate=lr)
    raise ValueError(name)


# ---------------------------------------------------------- STEP 4: training
def train(model, train_set, val_set, optimizer, epochs, batch_size, log_csv, reduce_lr=True):
    """Binary cross-entropy (one yes/no problem per class); early stopping on fold 9."""
    import tensorflow as tf
    model.compile(optimizer=optimizer,
                  loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(name="auc", multi_label=True)])
    cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=6,
                                            restore_best_weights=True),
           tf.keras.callbacks.CSVLogger(str(log_csv))]   # per-epoch history saved to disk
    if reduce_lr:   # off in the optimizer study, so each optimizer keeps its own fixed rate
        cbs.append(tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3))
    return model.fit(*train_set, validation_data=val_set, epochs=epochs,
                     batch_size=batch_size, callbacks=cbs, verbose=2)


# -------------------------------------------------------- STEP 5: evaluation
def tune_thresholds(P_val, Y_val):
    """Per class, pick the decision threshold that maximises F1 on the validation fold.
    0.5 is a poor default for rare classes such as HYP (12% of records)."""
    grid = np.linspace(0.05, 0.95, 91)
    return np.array([grid[np.argmax([f1_score(Y_val[:, i], P_val[:, i] >= t, zero_division=0)
                                     for t in grid])] for i in range(Y_val.shape[1])])


def evaluate(model, val_set, test_set, name):
    """Test-fold metrics. Thresholds come from fold 9, never from the test fold."""
    P_val = model.predict(val_set[0], batch_size=256, verbose=0)
    X, Y = test_set
    P = model.predict(X, batch_size=256, verbose=0)
    thr = tune_thresholds(P_val, val_set[1])
    pred05, pred = (P >= 0.5).astype(int), (P >= thr).astype(int)
    res = {"model": name,
           "macro_auc": float(roc_auc_score(Y, P, average="macro")),
           "macro_f1_at_0.5": float(f1_score(Y, pred05, average="macro", zero_division=0)),
           "macro_f1_tuned": float(f1_score(Y, pred, average="macro", zero_division=0)),
           "thresholds": {c: float(t) for c, t in zip(CLASSES, thr)},
           "per_class_auc": {c: float(roc_auc_score(Y[:, i], P[:, i])) for i, c in enumerate(CLASSES)},
           "per_class_f1_tuned": {c: float(f1_score(Y[:, i], pred[:, i], zero_division=0))
                                  for i, c in enumerate(CLASSES)}}
    return res, multilabel_confusion_matrix(Y, pred)      # one 2x2 matrix per class


def plot_history(logs, path, title):
    """Train (solid) and validation (dashed) loss and AUC per epoch, read from the CSV logs."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, csv in logs.items():
        h = pd.read_csv(csv)
        line, = ax[0].plot(h["loss"], label=f"{name} train")
        ax[0].plot(h["val_loss"], "--", color=line.get_color(), label=f"{name} val")
        ax[1].plot(h["auc"], color=line.get_color(), label=f"{name} train")
        ax[1].plot(h["val_auc"], "--", color=line.get_color(), label=f"{name} val")
    ax[0].set_title("Binary cross-entropy loss"); ax[1].set_title("Macro AUC")
    for a in ax:
        a.set_xlabel("epoch"); a.legend(fontsize=7)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_confusions(cms, name):
    fig, axes = plt.subplots(1, 5, figsize=(16, 3))
    for ax, cm, c in zip(axes, cms, CLASSES):
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha="center", va="center")
        ax.set_title(c); ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
    fig.suptitle(f"{name}: per-class confusion matrices (test fold 10, tuned thresholds)")
    fig.tight_layout(); fig.savefig(OUT_DIR / f"confusion_{name}.png", dpi=120); plt.close(fig)


# ------------------------------------------------------------------ MODES
def run_main(args, train_set, val_set, test_set):
    """Train the MLP baseline and the CNN (Adam), evaluate both on fold 10."""
    import tensorflow as tf
    results, logs = [], {}
    for name, builder in [("mlp_baseline", build_mlp), ("cnn1d", build_cnn)]:
        print(f"\n=== Training {name} ===")
        tf.keras.utils.set_random_seed(SEED)
        model = builder()
        model.summary()
        logs[name] = OUT_DIR / f"history_{name}.csv"
        train(model, train_set, val_set, make_optimizer("adam", args.lr),
              args.epochs, args.batch_size, logs[name])
        res, cms = evaluate(model, val_set, test_set, name)
        results.append(res); plot_confusions(cms, name)
        model.save(OUT_DIR / f"{name}.keras")
        print(json.dumps(res, indent=2))
    plot_history(logs, OUT_DIR / "training_curves.png", "MLP baseline vs 1D CNN (Adam)")
    (OUT_DIR / "test_results.json").write_text(json.dumps(results, indent=2))


def run_evaluate_only(val_set, test_set):
    """Load the saved models and evaluate on fold 10 - no training needed."""
    import tensorflow as tf
    results = []
    for name in ["mlp_baseline", "cnn1d"]:
        path = OUT_DIR / f"{name}.keras"
        if not path.exists():
            print(f"skip {name}: {path.name} not found"); continue
        res, cms = evaluate(tf.keras.models.load_model(path), val_set, test_set, name)
        results.append(res); plot_confusions(cms, name)
        print(json.dumps(res, indent=2))
    (OUT_DIR / "test_results.json").write_text(json.dumps(results, indent=2))


def run_optimizer_study(args, train_set, val_set, test_set):
    """Same CNN, same seed, same epochs; only the optimizer and learning rate change.
    No learning-rate schedule, so each setting is compared at its own fixed rate."""
    import tensorflow as tf
    study_dir = OUT_DIR / "optimizer_study"
    study_dir.mkdir(exist_ok=True)
    rows, logs = [], {}
    for opt in ["sgd", "sgd_momentum", "adam"]:
        for lr in args.study_lrs:
            tag = f"{opt}_lr{lr}"
            print(f"\n=== Optimizer study: {tag} ===")
            tf.keras.utils.set_random_seed(SEED)
            model = build_cnn()
            logs[tag] = study_dir / f"history_{tag}.csv"
            train(model, train_set, val_set, make_optimizer(opt, lr), args.study_epochs,
                  args.batch_size, logs[tag], reduce_lr=False)
            res, _ = evaluate(model, val_set, test_set, tag)
            h = pd.read_csv(logs[tag])
            rows.append({"optimizer": opt, "lr": lr, "epochs_run": len(h),
                         "best_val_auc": round(float(h["val_auc"].max()), 4),
                         "test_macro_auc": round(res["macro_auc"], 4),
                         "test_macro_f1_tuned": round(res["macro_f1_tuned"], 4)})
            print(rows[-1])
            pd.DataFrame(rows).to_csv(study_dir / "optimizer_study.csv", index=False)  # saved as it goes
    plot_history(logs, study_dir / "optimizer_study_curves.png",
                 "1D CNN: SGD vs SGD + momentum vs Adam")
    print(pd.DataFrame(rows).to_string(index=False))


# ------------------------------------------------------------------ MAIN
def main():
    p = argparse.ArgumentParser(description="CS591 P3 Part 2: 1D CNN on PTB-XL")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA,
                   help="folder containing ptbxl_database.csv (default: data/ptb-xl)")
    p.add_argument("--evaluate-only", action="store_true", help="evaluate saved .keras models")
    p.add_argument("--optimizer-study", action="store_true", help="run the optimizer comparison")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate for the main run")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--study-epochs", type=int, default=15)
    p.add_argument("--study-lrs", type=float, nargs="+", default=[0.01, 0.001])
    args = p.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    CACHE.parent.mkdir(exist_ok=True)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)

    X, Y, folds = load_dataset(args.data_dir)
    print("signals", X.shape, "labels", Y.shape, "| class counts:",
          dict(zip(CLASSES, Y.sum(0).astype(int))))
    train_set, val_set, test_set = split_and_normalize(X, Y, folds)
    del X                                                 # free ~1 GB before training
    print("train/val/test sizes:", len(train_set[0]), len(val_set[0]), len(test_set[0]))

    if args.evaluate_only:
        run_evaluate_only(val_set, test_set)
    elif args.optimizer_study:
        run_optimizer_study(args, train_set, val_set, test_set)
    else:
        run_main(args, train_set, val_set, test_set)
    print("Done. See", OUT_DIR)


if __name__ == "__main__":
    main()

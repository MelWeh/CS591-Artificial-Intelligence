"""
CS 591 Project 3 - Part 2: Multi-label ECG superclass classification on PTB-XL
Task : 12-lead, 10 s ECG (100 Hz -> 1000 samples x 12 leads)  ->  5 diagnostic superclasses
       NORM, MI, STTC, CD, HYP   (a record can have several labels -> multi-label)
Split: recommended by the dataset authors: folds 1-8 train, fold 9 validation, fold 10 test.
Models: (1) MLP baseline  (2) 1D CNN (main model)

Usage:
    1. Download PTB-XL (see README steps) and set PTBXL_DIR below.
    2. pip install tensorflow wfdb pandas scikit-learn matplotlib
    3. python part2_ptbxl_ecg.py
"""
import os, ast, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, f1_score, multilabel_confusion_matrix

PTBXL_DIR = "ptb-xl-1.0.1/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"          # folder containing ptbxl_database.csv, scp_statements.csv, records100/
OUT_DIR = "results_part2"
CACHE = os.path.join(OUT_DIR, "ptbxl_100hz_cache.npz")
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
SEED = 42
os.makedirs(OUT_DIR, exist_ok=True)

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
        X[i] = wfdb.rdsamp(os.path.join(root, f))[0]
        if i % 2000 == 0:
            print(f"  loaded {i}/{len(meta)}")
    return X

def load_dataset():
    meta = pd.read_csv(os.path.join(PTBXL_DIR, "ptbxl_database.csv"), index_col="ecg_id")
    meta["scp_codes"] = meta["scp_codes"].apply(ast.literal_eval)
    scp = pd.read_csv(os.path.join(PTBXL_DIR, "scp_statements.csv"), index_col=0)
    Y = build_labels(meta, scp)
    keep = Y.sum(axis=1) > 0                              # drop records with no superclass label
    meta, Y = meta[keep], Y[keep]
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        X = d["X"]
        assert len(X) == len(meta), "cache does not match metadata - delete it"
    else:
        X = load_signals(meta, PTBXL_DIR)
        np.savez_compressed(CACHE, X=X)
    return X, Y, meta["strat_fold"].values

def split_and_normalize(X, Y, folds):
    tr, va, te = folds <= 8, folds == 9, folds == 10
    mean = X[tr].mean(axis=(0, 1), keepdims=True)         # per-lead stats from TRAIN only
    std = X[tr].std(axis=(0, 1), keepdims=True) + 1e-8
    X = (X - mean) / std
    return (X[tr], Y[tr]), (X[va], Y[va]), (X[te], Y[te])

# ------------------------------------------------------------ STEP 3: models
def build_mlp(input_shape=(1000, 12), n_out=5):
    """Baseline: flatten the whole ECG -> two dense layers."""
    import tensorflow as tf
    L = tf.keras.layers
    return tf.keras.Sequential([
        L.Input(input_shape), L.Flatten(),
        L.Dense(256, activation="relu"), L.Dropout(0.3),
        L.Dense(64, activation="relu"), L.Dropout(0.3),
        L.Dense(n_out, activation="sigmoid")], name="mlp_baseline")

def build_cnn(input_shape=(1000, 12), n_out=5):
    """Main model: stacked Conv1D blocks (conv -> BN -> ReLU -> pool), global pooling, sigmoid head."""
    import tensorflow as tf
    L = tf.keras.layers
    x_in = L.Input(input_shape)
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

# ---------------------------------------------------------- STEP 4: training
def train(model, train_set, val_set, epochs=30, batch_size=64, lr=1e-3):
    import tensorflow as tf
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="binary_crossentropy",             # one binary problem per class
                  metrics=[tf.keras.metrics.AUC(name="auc", multi_label=True)])
    cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=6,
                                            restore_best_weights=True),
           tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)]
    return model.fit(*train_set, validation_data=val_set, epochs=epochs,
                     batch_size=batch_size, callbacks=cbs, verbose=2)

# -------------------------------------------------------- STEP 5: evaluation
def evaluate(model, test_set, name):
    X, Y = test_set
    P = model.predict(X, batch_size=256, verbose=0)
    pred = (P >= 0.5).astype(int)
    res = {"model": name,
           "macro_auc": float(roc_auc_score(Y, P, average="macro")),
           "macro_f1": float(f1_score(Y, pred, average="macro", zero_division=0)),
           "per_class_auc": {c: float(roc_auc_score(Y[:, i], P[:, i])) for i, c in enumerate(CLASSES)},
           "per_class_f1": {c: float(f1_score(Y[:, i], pred[:, i], zero_division=0)) for i, c in enumerate(CLASSES)}}
    cms = multilabel_confusion_matrix(Y, pred)            # one 2x2 matrix per class
    return res, cms

def plot_history(histories):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, h in histories.items():
        ax[0].plot(h.history["loss"], label=f"{name} train"); ax[0].plot(h.history["val_loss"], "--", label=f"{name} val")
        ax[1].plot(h.history["auc"], label=f"{name} train"); ax[1].plot(h.history["val_auc"], "--", label=f"{name} val")
    ax[0].set_title("Loss"); ax[1].set_title("AUC")
    for a in ax: a.set_xlabel("epoch"); a.legend()
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/training_curves.png", dpi=120); plt.close(fig)

def plot_confusions(cms, name):
    fig, axes = plt.subplots(1, 5, figsize=(16, 3))
    for ax, cm, c in zip(axes, cms, CLASSES):
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha="center", va="center")
        ax.set_title(c); ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
    fig.suptitle(f"{name}: per-class confusion matrices (test fold 10)")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/confusion_{name}.png", dpi=120); plt.close(fig)

# ------------------------------------------------------------------ MAIN
if __name__ == "__main__":
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    X, Y, folds = load_dataset()
    print("signals", X.shape, "labels", Y.shape, "| class counts:", dict(zip(CLASSES, Y.sum(0).astype(int))))
    train_set, val_set, test_set = split_and_normalize(X, Y, folds)
    print("train/val/test sizes:", len(train_set[0]), len(val_set[0]), len(test_set[0]))

    results, histories = [], {}
    for name, builder in [("mlp_baseline", build_mlp), ("cnn1d", build_cnn)]:
        print(f"\n=== Training {name} ===")
        model = builder()
        model.summary()
        histories[name] = train(model, train_set, val_set)
        res, cms = evaluate(model, test_set, name)
        results.append(res); plot_confusions(cms, name)
        model.save(f"{OUT_DIR}/{name}.keras")
        print(json.dumps(res, indent=2))

    plot_history(histories)
    with open(f"{OUT_DIR}/test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Done. See", OUT_DIR)

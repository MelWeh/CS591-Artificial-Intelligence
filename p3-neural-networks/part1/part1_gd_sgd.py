"""
CS 591 Project 3 - Part 1: Gradient Descent vs. (mini-batch) Stochastic Gradient Descent
Fits a polynomial  Y = w0*x^(n-1) + ... + w_(n-2)*x + w_(n-1)  to the 100 (X, Y) points.

Run:  python part1_gd_sgd.py
Outputs go to ./results/
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

DATA_PATH = "Part1_x_y_Values.txt"   # change if your file lives elsewhere
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------- STEP 1: data
def load_data(path):
    """Read the X/Y file (skips the 'X   Y' header line, handles tabs/CRLF)."""
    xs, ys = [], []
    with open(path) as f:
        for line in f:
            parts = line.split()
            try:
                xs.append(float(parts[0])); ys.append(float(parts[1]))
            except (ValueError, IndexError):
                continue                      # header / blank line
    return np.array(xs), np.array(ys)

# ----------------------------------------------------------- STEP 2: features
def scale_x(x):
    """Map X from [0, 10] to [-1, 1]. Without this, x^4, x^5 ... are huge
    and gradient descent at lr=0.01 diverges."""
    return (x - 5.0) / 5.0

def make_features(x_scaled, n_features):
    """Design matrix [x^(n-1), ..., x^2, x, 1]  ->  shape (N, n_features)."""
    return np.vstack([x_scaled ** p for p in range(n_features - 1, -1, -1)]).T

# ------------------------------------------------------------- STEP 3: losses
def mse(Phi, y, w):
    return np.mean((Phi @ w - y) ** 2)

def gradient(Phi, y, w):
    """d/dw of MSE = (2/m) * Phi^T (Phi w - y)"""
    m = len(y)
    return (2.0 / m) * Phi.T @ (Phi @ w - y)

# ------------------------------------------------------------ STEP 4: GD, SGD
def gradient_descent(Phi, y, lr=0.01, epochs=2000):
    """Full-batch GD: one weight update per epoch using ALL 100 points."""
    w = np.zeros(Phi.shape[1])
    W_hist, loss_hist = [w.copy()], [mse(Phi, y, w)]   # index 0 = initial weights
    for _ in range(epochs):
        w = w - lr * gradient(Phi, y, w)
        W_hist.append(w.copy()); loss_hist.append(mse(Phi, y, w))
    return np.array(W_hist), np.array(loss_hist)

def sgd(Phi, y, lr=0.01, epochs=2000, batch_size=1, seed=0):
    """SGD / mini-batch SGD: shuffle each epoch, update after every batch.
    batch_size=1 -> pure SGD, batch_size=10 -> mini-batch SGD.
    Weights are recorded once per epoch (after all batches)."""
    rng = np.random.default_rng(seed)
    m = len(y)
    w = np.zeros(Phi.shape[1])
    W_hist, loss_hist = [w.copy()], [mse(Phi, y, w)]
    for _ in range(epochs):
        idx = rng.permutation(m)
        for s in range(0, m, batch_size):
            b = idx[s:s + batch_size]
            w = w - lr * gradient(Phi[b], y[b], w)
        W_hist.append(w.copy()); loss_hist.append(mse(Phi, y, w))
    return np.array(W_hist), np.array(loss_hist)

# ------------------------------------------------- STEP 5: outputs per run
def save_weight_history(W_hist, loss_hist, name):
    """CSV with the weights + loss at every epoch (epoch 0 = initial)."""
    n = W_hist.shape[1]
    header = "epoch," + ",".join(f"w{i}" for i in range(n)) + ",mse"
    table = np.column_stack([np.arange(len(W_hist)), W_hist, loss_hist])
    np.savetxt(f"{OUT_DIR}/{name}_weights.csv", table, delimiter=",",
               header=header, comments="")

def curve(x_dense_scaled, w):
    return make_features(x_dense_scaled, len(w)) @ w

def plot_selected_epochs(x, y, W_hist, name, epochs_to_show):
    """Grid of fitting curves at chosen epochs (good for the report)."""
    xd = np.linspace(0, 10, 300)
    xds = scale_x(xd)
    k = len(epochs_to_show)
    cols = 4; rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), sharey=True)
    for ax, e in zip(np.atleast_1d(axes).ravel(), epochs_to_show):
        ax.scatter(x, y, s=8, c="tab:blue", alpha=0.6)
        ax.plot(xd, curve(xds, W_hist[e]), "r-", lw=2)
        ax.set_title(f"Epoch {e}"); ax.set_ylim(-5, 25)
    for ax in np.atleast_1d(axes).ravel()[k:]:
        ax.axis("off")
    fig.suptitle(name); fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{name}_curves.png", dpi=120); plt.close(fig)

def save_every_epoch_png(x, y, W_hist, name, n_epochs=30):
    """One PNG per epoch for the first n_epochs (the '+10 each epoch' item)."""
    d = f"{OUT_DIR}/{name}_per_epoch"; os.makedirs(d, exist_ok=True)
    xd = np.linspace(0, 10, 300); xds = scale_x(xd)
    for e in range(min(n_epochs, len(W_hist) - 1) + 1):
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(x, y, s=10); ax.plot(xd, curve(xds, W_hist[e]), "r-", lw=2)
        ax.set_ylim(-5, 25); ax.set_title(f"{name} - epoch {e}")
        fig.savefig(f"{d}/epoch_{e:04d}.png", dpi=80); plt.close(fig)

def save_gif(x, y, W_hist, loss_hist, name, step):
    """Animated fitting curve; one frame every `step` epochs."""
    xd = np.linspace(0, 10, 300); xds = scale_x(xd)
    frames = list(range(0, len(W_hist), step))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(x, y, s=10); line, = ax.plot([], [], "r-", lw=2)
    ax.set_ylim(-5, 25); ax.set_xlim(0, 10)
    title = ax.set_title("")
    def update(i):
        e = frames[i]
        line.set_data(xd, curve(xds, W_hist[e]))
        title.set_text(f"{name}  epoch {e}  MSE={loss_hist[e]:.2f}")
        return line, title
    FuncAnimation(fig, update, frames=len(frames)).save(
        f"{OUT_DIR}/{name}.gif", writer=PillowWriter(fps=8))
    plt.close(fig)

# --------------------------------------------------------------- STEP 6: main
def run_experiment(x, y, method, n_features, lr, epochs, batch_size=10):
    Phi = make_features(scale_x(x), n_features)
    if method == "GD":
        return gradient_descent(Phi, y, lr, epochs)
    return sgd(Phi, y, lr, epochs, batch_size)

if __name__ == "__main__":
    x, y = load_data(DATA_PATH)
    print(f"Loaded {len(x)} points")

    EPOCHS = 2000
    # (method, n_features, learning rate). 3 features = required baseline.
    # 4 & 5 features and lr 0.1 / 0.001 = the extra-credit experiments.
    experiments = []
    for method in ("GD", "SGD"):
        for nf in (3, 4, 5, 6):
            experiments.append((method, nf, 0.01))
        for lr in (0.1, 0.001):
            experiments.append((method, 4, lr))

    # Closed-form least squares as a reference "best possible" MSE per feature count
    best = {nf: mse(make_features(scale_x(x), nf), y,
                    np.linalg.lstsq(make_features(scale_x(x), nf), y, rcond=None)[0])
            for nf in (3, 4, 5, 6)}

    summary = []
    for method, nf, lr in experiments:
        name = f"{method}_{nf}feat_lr{lr}"
        W, L = run_experiment(x, y, method, nf, lr, EPOCHS)
        save_weight_history(W, L, name)
        shown = sorted(set([0, 1, 2, 5, 10, 50, 100, 250, 500, 1000, EPOCHS]))
        plot_selected_epochs(x, y, W, name, shown)
        if nf == 3 and lr == 0.01:                      # the main required runs
            save_every_epoch_png(x, y, W, name, n_epochs=30)
            save_gif(x, y, W, L, name, step=20)
        summary.append((name, L[-1], best[nf]))
        print(f"{name:22s} final MSE = {L[-1]:9.4f}   (least-squares optimum {best[nf]:.4f})")
        print(f"{'':22s} final weights = {np.round(W[-1], 3)}")

    # Loss-vs-epoch comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, method in zip(axes, ("GD", "SGD")):
        for nf in (3, 4, 5, 6):
            W, L = run_experiment(x, y, method, nf, 0.01, EPOCHS)
            ax.plot(L, label=f"{nf} features")
        ax.set_yscale("log"); ax.set_title(f"{method}, lr=0.01")
        ax.set_xlabel("epoch"); ax.set_ylabel("MSE"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/loss_curves.png", dpi=120)
    print("Done. See the results/ folder.")

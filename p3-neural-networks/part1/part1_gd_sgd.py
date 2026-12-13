"""
CS 591 Project 3 - Part 1: Gradient Descent vs. (mini-batch) Stochastic Gradient Descent
Fits a polynomial  Y = w0*x^(n-1) + ... + w_(n-2)*x + w_(n-1)  to the 100 (X, Y) points.

Run (from anywhere):  python part1/part1_gd_sgd.py
Outputs go to part1/results/

Outputs per run (name = <method>_<n>feat_lr<lr>):
  <name>_weights.csv     weights + MSE for EVERY epoch, both in the scaled space the
                         optimizer works in (w0..) and converted to original X units
                         (coef_X^p), plus the fitted equation as text
  <name>_all_epochs.png  the fitted curve of EVERY epoch on one plot (colour = epoch),
                         with snapshot panels that print the equation
  <name>_curves.png      grid of curves at selected epochs
  3-feature, lr=0.01 runs also get one PNG per epoch for the first 30 epochs and a GIF.
"""
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

HERE = Path(__file__).resolve().parent          # paths work no matter where you run from
DATA_PATH = HERE / "Part1_x_y_Values.txt"
OUT_DIR = str(HERE / "results")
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

def to_original_units(w):
    """Convert weights on s = (X-5)/5 into coefficients on X (highest power first).
    Substitutes s = X/5 - 1 into the polynomial and expands it, so the same curve
    can be written as e.g.  Y = a*X^2 + b*X + c  for the report."""
    coeffs = np.poly1d(w)(np.poly1d([0.2, -1.0])).coeffs
    return np.concatenate([np.zeros(len(w) - len(coeffs)), coeffs])

def equation(w):
    """Readable fitted equation in original X units, e.g. 'Y = 0.21*X^3 - 3.2*X^2 + ...'."""
    c = to_original_units(w); n = len(c)
    parts = []
    for coef, p in zip(c, range(n - 1, -1, -1)):
        term = f"{abs(coef):.4g}" + ("" if p == 0 else "*X" if p == 1 else f"*X^{p}")
        parts.append(("- " if coef < 0 else "+ ") + term)
    return "Y = " + " ".join(parts).lstrip("+ ")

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
    """CSV with the weights + loss at every epoch (epoch 0 = initial).
    w0.. are the weights the optimizer updates (on scaled s); coef_X^p are the same
    curve in original X units; 'equation' is that curve written out."""
    n = W_hist.shape[1]
    header = (["epoch"] + [f"w{i}" for i in range(n)]
              + [f"coef_X^{p}" for p in range(n - 1, -1, -1)] + ["mse", "equation"])
    with open(f"{OUT_DIR}/{name}_weights.csv", "w") as f:
        f.write(",".join(header) + "\n")
        for e, (w, loss) in enumerate(zip(W_hist, loss_hist)):
            vals = [str(e)] + [f"{v:.6g}" for v in w] + \
                   [f"{v:.6g}" for v in to_original_units(w)] + [f"{loss:.6g}", f'"{equation(w)}"']
            f.write(",".join(vals) + "\n")

def plot_all_epochs(x, y, W_hist, loss_hist, name):
    """The fitted curve of EVERY epoch on one axis (colour = epoch), plus four
    snapshot panels with the equation - covers 'show the fitting curve for each epoch'."""
    xd = np.linspace(0, 10, 300); Phi_d = make_features(scale_x(xd), W_hist.shape[1])
    E = len(W_hist) - 1
    fig = plt.figure(figsize=(15, 6))
    ax = fig.add_subplot(1, 2, 1)
    cmap = plt.get_cmap("viridis")
    for e in range(1, E + 1):
        ax.plot(xd, Phi_d @ W_hist[e], color=cmap(e / E), lw=0.5, alpha=0.4)
    ax.scatter(x, y, s=10, c="black", zorder=3, label="data")
    ax.plot(xd, Phi_d @ W_hist[-1], "r-", lw=2, label=f"epoch {E}")
    fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(1, E)), ax=ax, label="epoch")
    ax.set_ylim(-5, 25); ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.legend(loc="upper right")
    ax.set_title(f"{name}: fitted curve at every epoch")
    for i, e in enumerate(sorted({1, E // 20, E // 4, E})):
        sub = fig.add_subplot(4, 2, 2 * (i + 1))
        sub.scatter(x, y, s=3, c="black"); sub.plot(xd, Phi_d @ W_hist[e], "r-")
        sub.set_ylim(-5, 25); sub.tick_params(labelsize=6)
        sub.set_title(f"epoch {e}, MSE {loss_hist[e]:.3g}:  {equation(W_hist[e])}", fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/{name}_all_epochs.png", dpi=110); plt.close(fig)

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
        ax.set_title(f"Epoch {e}\n{equation(W_hist[e])}", fontsize=7); ax.set_ylim(-5, 25)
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
        ax.set_ylim(-5, 25); ax.set_title(f"{name} - epoch {e}\n{equation(W_hist[e])}", fontsize=8)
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
        plot_all_epochs(x, y, W, L, name)
        shown = sorted(set([0, 1, 2, 5, 10, 50, 100, 250, 500, 1000, EPOCHS]))
        plot_selected_epochs(x, y, W, name, shown)
        if nf == 3 and lr == 0.01:                      # the main required runs
            save_every_epoch_png(x, y, W, name, n_epochs=30)
            save_gif(x, y, W, L, name, step=20)
        summary.append((name, L[-1], best[nf]))
        print(f"{name:22s} final MSE = {L[-1]:9.4f}   (least-squares optimum {best[nf]:.4f})")
        print(f"{'':22s} {equation(W[-1])}")

    # Loss-vs-epoch comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, method in zip(axes, ("GD", "SGD")):
        for nf in (3, 4, 5, 6):
            W, L = run_experiment(x, y, method, nf, 0.01, EPOCHS)
            ax.plot(L, label=f"{nf} features")
        ax.set_yscale("log"); ax.set_title(f"{method}, lr=0.01")
        ax.set_xlabel("epoch"); ax.set_ylabel("MSE"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/loss_curves.png", dpi=120)

    # Summary table for the report
    with open(f"{OUT_DIR}/summary.csv", "w") as f:
        f.write("run,final_mse,least_squares_optimum\n")
        for name, final, opt in summary:
            f.write(f"{name},{final:.6g},{opt:.6g}\n")
    print("Done. See the results/ folder.")

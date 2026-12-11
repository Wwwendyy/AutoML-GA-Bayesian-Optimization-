"""
Shared utilities for Assignment 4 (AutoML):
  * data loading + stratified 80/20 train/validation split
  * a one-hidden-layer MLP written in NumPy, trained with mini-batch SGD
  * macro-averaged F1 score (own implementation, checked against sklearn in tests)
  * a cached "black-box" fitness: validation macro-F1 at convergence for (B, activation)

Only NumPy is required for the model, so every algorithm detail (forward pass,
back-prop, SGD update, early stopping) is visible and testable.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

ACTIVATIONS = ("relu", "sigmoid", "tanh")
B_MIN, B_MAX = 16, 1024
NUM_CLASSES = 10


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def _find(data_dir: str, names):
    for n in names:
        p = os.path.join(data_dir, n)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"None of {names} found in {data_dir}")


def _prep_X(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X).reshape(len(X), -1).astype(np.float32)
    if X.max() > 1.5:  # stored as 0..255 -> scale to 0..1
        X /= 255.0
    return X


def _prep_y(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] > 1:  # one-hot -> integer labels
        y = y.argmax(1)
    return y.reshape(-1).astype(np.int64)


def _load_federated(path):
    """LEAF/FEMNIST format: object array of per-client dicts {'images', 'labels'} -> pooled arrays."""
    clients = np.load(path, allow_pickle=True)
    X = np.concatenate([np.asarray(c["images"]) for c in clients])
    y = np.concatenate([np.asarray(c["labels"]).reshape(-1) for c in clients])
    return X, y


def load_data(data_dir: str, digits_only: bool = True, verbose: bool = True, invert: bool = True):
    """Load train/test data.

    Supports two layouts:
      1. train_data.npy / test_data.npy (FEMNIST, one dict per client, 62 classes: 0-9 digits,
         10-61 letters). Clients are pooled and only labels 0-9 are kept (the assignment uses
         the digits-only subset, 10 classes).
      2. train_X.npy, train_y.npy, test_X.npy, test_y.npy (also 'train X.npy' naming).
    """
    if os.path.exists(os.path.join(data_dir, "train_data.npy")):
        Xtr, ytr = _load_federated(os.path.join(data_dir, "train_data.npy"))
        Xte, yte = _load_federated(os.path.join(data_dir, "test_data.npy"))
        n_tr, n_te = len(ytr), len(yte)
        if digits_only:
            ytr, yte = _prep_y(ytr), _prep_y(yte)
            mtr, mte = ytr < NUM_CLASSES, yte < NUM_CLASSES
            Xtr, ytr, Xte, yte = Xtr[mtr], ytr[mtr], Xte[mte], yte[mte]
        if verbose:
            print(f"[data] FEMNIST format: kept {len(ytr)}/{n_tr} train and {len(yte)}/{n_te} test "
                  f"samples with digit labels 0-9")
        Xtr, Xte, ytr, yte = _prep_X(Xtr), _prep_X(Xte), _prep_y(ytr), _prep_y(yte)
        # FEMNIST images are dark ink on a white background (background = 1.0, ~96% of pixels).
        # Invert to MNIST convention (background 0) so most inputs are 0 and gradients are
        # driven by the strokes; decision based on the TRAINING data only, applied to both.
        if invert and Xtr.mean() > 0.5:
            Xtr, Xte = 1.0 - Xtr, 1.0 - Xte
            if verbose:
                print("[data] inverted images (white background -> 0)")
        if ytr.max() >= NUM_CLASSES or yte.max() >= NUM_CLASSES:
            raise ValueError("labels >= 10 present; use digits_only=True")
        return Xtr, ytr, Xte, yte
    Xtr = np.load(_find(data_dir, ["train_X.npy", "train X.npy", "trainX.npy"]))
    ytr = np.load(_find(data_dir, ["train_y.npy", "train y.npy", "trainy.npy"]))
    Xte = np.load(_find(data_dir, ["test_X.npy", "test X.npy", "testX.npy"]))
    yte = np.load(_find(data_dir, ["test_y.npy", "test y.npy", "testy.npy"]))
    Xtr, Xte, ytr, yte = _prep_X(Xtr), _prep_X(Xte), _prep_y(ytr), _prep_y(yte)
    if len(Xtr) != len(ytr) or len(Xte) != len(yte):
        raise ValueError("X / y length mismatch")
    if not np.isfinite(Xtr).all() or not np.isfinite(Xte).all():
        raise ValueError("Non-finite pixel values in data")
    return Xtr, ytr, Xte, yte


def stratified_split(X, y, val_frac=0.2, seed=0):
    """Stratified 80/20 split so every digit is present in both parts."""
    rng = np.random.default_rng(seed)
    tr_idx, va_idx = [], []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        n_val = int(round(val_frac * len(idx)))
        if len(idx) >= 2:  # edge case: keep at least one sample on each side
            n_val = min(max(n_val, 1), len(idx) - 1)
        va_idx.append(idx[:n_val])
        tr_idx.append(idx[n_val:])
    tr_idx = rng.permutation(np.concatenate(tr_idx))
    va_idx = rng.permutation(np.concatenate(va_idx))
    return X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], tr_idx, va_idx


def make_synthetic(n=3000, d=784, seed=0, noise=1.0):
    """Gaussian-blob stand-in for EMNIST (used by --synthetic and the tests)."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1, (NUM_CLASSES, d)).astype(np.float32)
    y = rng.integers(0, NUM_CLASSES, n)
    X = centers[y] + noise * rng.normal(0, 1, (n, d)).astype(np.float32)
    X = (X - X.min()) / (X.max() - X.min())
    return X.astype(np.float32), y.astype(np.int64)


# --------------------------------------------------------------------------------------
# Metric
# --------------------------------------------------------------------------------------
def macro_f1(y_true, y_pred, num_classes=NUM_CLASSES):
    """Macro F1 over all `num_classes` classes.
    Edge cases: a class with TP+FP+FN == 0 (absent from truth AND prediction) is
    skipped; a class never predicted but present gets F1 = 0 (no division by zero)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    f1s = []
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


# --------------------------------------------------------------------------------------
# Model: 784 -> H (activation) -> 10 softmax
# --------------------------------------------------------------------------------------
def _act(z, name):
    if name == "relu":
        return np.maximum(z, 0)
    if name == "sigmoid":  # numerically stable sigmoid (no overflow for large |z|)
        out = np.empty_like(z)
        pos = z >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        out[~pos] = ez / (1.0 + ez)
        return out
    if name == "tanh":
        return np.tanh(z)
    raise ValueError(f"Unknown activation {name!r}")


def _act_grad(z, a, name):
    if name == "relu":
        return (z > 0).astype(z.dtype)
    if name == "sigmoid":
        return a * (1 - a)
    if name == "tanh":
        return 1 - a * a
    raise ValueError(name)


def softmax(logits):
    logits = logits - logits.max(1, keepdims=True)  # stability
    e = np.exp(logits)
    return e / e.sum(1, keepdims=True)


class MLP:
    def __init__(self, d_in, hidden, d_out, activation, seed=0, dtype=np.float32):
        if activation not in ACTIVATIONS:
            raise ValueError(activation)
        rng = np.random.default_rng(seed)
        # He init for ReLU, Xavier/Glorot for sigmoid / tanh
        s1 = np.sqrt(2.0 / d_in) if activation == "relu" else np.sqrt(1.0 / d_in)
        if activation == "sigmoid":
            s1 *= 4.0 / np.sqrt(2)  # Glorot's sigmoid correction (roughly)
        self.W1 = (rng.normal(0, 1, (d_in, hidden)) * s1).astype(dtype)
        self.b1 = np.zeros(hidden, dtype)
        self.W2 = (rng.normal(0, 1, (hidden, d_out)) * np.sqrt(1.0 / hidden)).astype(dtype)
        self.b2 = np.zeros(d_out, dtype)
        self.activation = activation

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def copy_params(self):
        return [p.copy() for p in self.params()]

    def set_params(self, ps):
        self.W1, self.b1, self.W2, self.b2 = [p.copy() for p in ps]

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = _act(z1, self.activation)
        logits = a1 @ self.W2 + self.b2
        return z1, a1, logits

    def loss_and_grads(self, X, y):
        n = len(X)
        z1, a1, logits = self.forward(X)
        p = softmax(logits)
        loss = -np.mean(np.log(p[np.arange(n), y] + 1e-12))
        d_logits = p
        d_logits[np.arange(n), y] -= 1
        d_logits /= n
        gW2 = a1.T @ d_logits
        gb2 = d_logits.sum(0)
        d_a1 = d_logits @ self.W2.T
        d_z1 = d_a1 * _act_grad(z1, a1, self.activation)
        gW1 = X.T @ d_z1
        gb1 = d_z1.sum(0)
        return loss, [gW1, gb1, gW2, gb2]

    def sgd_step(self, grads, lr):
        for p, g in zip(self.params(), grads):
            p -= lr * g

    def predict(self, X, chunk=4096):
        out = []
        for i in range(0, len(X), chunk):
            out.append(self.forward(X[i:i + chunk])[2].argmax(1))
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
@dataclass
class TrainConfig:
    hidden: int = 128
    lr: float = 0.05
    max_epochs: int = 300
    patience: int = 10         # early stopping = "convergence" of the validation F1
    min_delta: float = 1e-4
    seed: int = 0


def iterate_minibatches(n, batch_size, rng):
    """Shuffled mini-batches covering every sample exactly once per epoch.
    Edge cases: B > n -> single full batch; last partial batch is kept."""
    batch_size = int(max(1, min(batch_size, n)))
    perm = rng.permutation(n)
    for i in range(0, n, batch_size):
        yield perm[i:i + batch_size]


def train_model(Xtr, ytr, Xval, yval, batch_size, activation, cfg: TrainConfig,
                record_train_f1=False, fixed_epochs=None, verbose=False):
    """Train with mini-batch SGD.

    If Xval is given: early stopping on validation macro-F1 (patience), restore best weights,
    return best (=converged) validation F1 and the epoch where it occurred.
    If fixed_epochs is given (final retraining on train+val): train exactly that many epochs.
    """
    if not (B_MIN <= batch_size <= B_MAX):
        raise ValueError(f"batch size {batch_size} outside [{B_MIN},{B_MAX}]")
    rng = np.random.default_rng(cfg.seed)
    model = MLP(Xtr.shape[1], cfg.hidden, NUM_CLASSES, activation, seed=cfg.seed)
    hist = {"epoch": [], "loss": [], "val_f1": [], "train_f1": []}
    best_f1, best_epoch, best_params, wait = -1.0, 0, model.copy_params(), 0
    diverged = False
    n_epochs = fixed_epochs if fixed_epochs is not None else cfg.max_epochs

    for ep in range(1, n_epochs + 1):
        losses = []
        for idx in iterate_minibatches(len(Xtr), batch_size, rng):
            loss, grads = model.loss_and_grads(Xtr[idx], ytr[idx])
            if not np.isfinite(loss):  # edge case: divergence -> stop, fitness from best so far
                diverged = True
                break
            model.sgd_step(grads, cfg.lr)
            losses.append(loss)
        if diverged:
            break
        hist["epoch"].append(ep)
        hist["loss"].append(float(np.mean(losses)))
        if record_train_f1:
            hist["train_f1"].append(macro_f1(ytr, model.predict(Xtr)))
        if Xval is not None:
            f1 = macro_f1(yval, model.predict(Xval))
            hist["val_f1"].append(f1)
            if f1 > best_f1 + cfg.min_delta:
                best_f1, best_epoch, best_params, wait = f1, ep, model.copy_params(), 0
            else:
                wait += 1
                if wait >= cfg.patience:
                    break
        if verbose:
            msg = f"  epoch {ep:3d} loss {hist['loss'][-1]:.4f}"
            if record_train_f1:
                msg += f" train_F1 {hist['train_f1'][-1]:.4f}"
            if Xval is not None:
                msg += f" val_F1 {hist['val_f1'][-1]:.4f}"
            print(msg, flush=True)

    if Xval is not None:
        model.set_params(best_params)
        if best_f1 < 0:  # diverged in the first epoch
            best_f1 = macro_f1(yval, model.predict(Xval))
    return model, {"best_val_f1": max(best_f1, 0.0), "best_epoch": best_epoch,
                   "diverged": diverged, "history": hist}


# --------------------------------------------------------------------------------------
# Black-box fitness with caching (shared by GA and BO)
# --------------------------------------------------------------------------------------
@dataclass
class Evaluator:
    Xtr: np.ndarray
    ytr: np.ndarray
    Xval: np.ndarray
    yval: np.ndarray
    cfg: TrainConfig
    cache: dict = field(default_factory=dict)
    log: list = field(default_factory=list)
    verbose: bool = True

    def __call__(self, B: int, activation: str) -> float:
        B = int(B)
        key = (B, activation)
        if key in self.cache:   # identical hyper-parameters -> identical (seeded) result
            self.log.append({"B": B, "act": activation, "f1": self.cache[key]["f1"], "cached": True})
            return self.cache[key]["f1"]
        t0 = time.time()
        _, info = train_model(self.Xtr, self.ytr, self.Xval, self.yval, B, activation, self.cfg)
        n_run = len(info["history"]["epoch"])
        rec = {"f1": info["best_val_f1"], "epoch": info["best_epoch"], "epochs_run": n_run,
               "hit_epoch_cap": n_run >= self.cfg.max_epochs and not info["diverged"],
               "diverged": info["diverged"], "seconds": time.time() - t0}
        if rec["hit_epoch_cap"]:
            print(f"    WARNING: B={B} {activation} stopped at max_epochs={self.cfg.max_epochs} "
                  f"before the validation F1 converged - increase --max_epochs", flush=True)
        self.cache[key] = rec
        self.log.append({"B": B, "act": activation, "f1": rec["f1"], "cached": False})
        if self.verbose:
            print(f"    eval B={B:4d} act={activation:7s} -> val F1 {rec['f1']:.4f} "
                  f"(best epoch {rec['epoch']}, {rec['seconds']:.1f}s)", flush=True)
        return rec["f1"]

    def n_unique(self):
        return len(self.cache)


def final_train_and_test(Xtr, ytr, Xval, yval, Xte, yte, B, activation, epochs, cfg, verbose=True):
    """Retrain on train+val with chosen hyper-parameters for `epochs` epochs
    (the epoch count at which the validation F1 converged during the search),
    record training F1 per epoch, then evaluate ONCE on the test set."""
    Xall = np.concatenate([Xtr, Xval])
    yall = np.concatenate([ytr, yval])
    model, info = train_model(Xall, yall, None, None, B, activation, cfg,
                              record_train_f1=True, fixed_epochs=max(1, int(epochs)),
                              verbose=verbose)
    test_f1 = macro_f1(yte, model.predict(Xte))
    return model, info["history"], test_f1


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, tuple):
            return list(o)
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=conv)


def get_data(args):
    """Returns Xtr, ytr, Xval, yval, Xte, yte (test is never touched before final eval)."""
    if args.synthetic:
        X2, y2 = make_synthetic(n=4000, seed=1, noise=3.0)
        X, y, Xte, yte = X2[:3000], y2[:3000], X2[3000:], y2[3000:]
    else:
        X, y, Xte, yte = load_data(args.data_dir)
    Xtr, ytr, Xval, yval, _, _ = stratified_split(X, y, 0.2, seed=args.seed)
    print(f"train {Xtr.shape}, val {Xval.shape}, test {Xte.shape}; "
          f"class counts train {np.bincount(ytr, minlength=10).tolist()}")
    return Xtr, ytr, Xval, yval, Xte, yte

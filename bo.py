"""
Part 2 - Bayesian Optimization with the `bayesian-optimization` package
(https://github.com/bayesian-optimization/BayesianOptimization, `pip install bayesian-optimization`).

The package only optimizes continuous boxes, so the two mixed hyper-parameters are
relaxed to continuous variables and decoded inside the black-box function:
    log2B in [4, 10]   -> B   = round(2 ** log2B)               (16 ... 1024)
    act   in [0, 3)    -> act = ACTIVATIONS[min(floor(act), 2)]  (relu | sigmoid | tanh)
Black box = validation macro-F1 at convergence (early stopping) of a model trained with (B, act).

Usage:
    python bo.py --data_dir data --init_points 5 --n_iter 20
    python bo.py --synthetic --quick
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from common import (ACTIVATIONS, B_MAX, B_MIN, Evaluator, TrainConfig, final_train_and_test,
                    get_data, save_json)

PBOUNDS = {"log2B": (np.log2(B_MIN), np.log2(B_MAX)), "act": (0.0, 3.0)}


def decode_bo(log2B, act):
    """Edge cases: bounds are inclusive in the package -> act == 3.0 must map to tanh, not
    index 3; log2B exactly 4 or 10 -> 16 / 1024; anything numerically outside is clipped."""
    B = int(np.clip(round(2 ** float(log2B)), B_MIN, B_MAX))
    a = int(np.clip(np.floor(float(act)), 0, len(ACTIVATIONS) - 1))
    return B, ACTIVATIONS[a]


def make_black_box(ev: Evaluator):
    def black_box(log2B, act):
        B, a = decode_bo(log2B, act)
        return ev(B, a)
    return black_box


def run_bo(black_box, init_points=5, n_iter=20, seed=0, verbose=2, gp_alpha=1e-4):
    from bayes_opt import BayesianOptimization
    opt = BayesianOptimization(f=black_box, pbounds=PBOUNDS, random_state=seed, verbose=verbose)
    # Several continuous points decode to the same discrete (B, act) and return the same value;
    # a small noise term keeps the GP kernel matrix well conditioned.
    try:
        opt.set_gp_params(alpha=gp_alpha)
    except Exception:
        pass
    opt.maximize(init_points=init_points, n_iter=n_iter)
    return opt


def write_progress_table(res, path, init_points):
    """Save the BO progress output (one row per black-box evaluation) as a text table, so it
    can be put in the report without relying on the console log. Columns mirror the package's
    own printout plus the decoded discrete hyper-parameters and the running best."""
    best = -np.inf
    lines = [f"{'iter':>4} | {'phase':>6} | {'target(valF1)':>13} | {'log2B':>7} | {'act(raw)':>8} | "
             f"{'B':>5} | {'activation':>10} | {'best so far':>11}",
             "-" * 92]
    for i, r in enumerate(res):
        best = max(best, r["target"])
        B, a = decode_bo(r["params"]["log2B"], r["params"]["act"])
        phase = "init" if i < init_points else "BO"
        mark = " *" if r["target"] == best else ""
        lines.append(f"{i + 1:>4} | {phase:>6} | {r['target']:>13.4f} | {r['params']['log2B']:>7.3f} | "
                     f"{r['params']['act']:>8.3f} | {B:>5d} | {a:>10} | {best:>11.4f}{mark}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------
def plot_progress(res, path):
    import matplotlib.pyplot as plt
    y = np.array([r["target"] for r in res])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, len(y) + 1), y, "o", alpha=0.6, label="evaluated point")
    ax.plot(range(1, len(y) + 1), np.maximum.accumulate(y), "-", lw=2, label="best so far")
    ax.set_xlabel("BO iteration")
    ax.set_ylabel("validation macro-F1")
    ax.set_title("Bayesian Optimization progress")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_surrogate(res, path, init_points):
    """Non-standard plot: a GP (same Matern-2.5 family the package uses) refitted on all
    observations, shown as posterior mean +- 2 std along log2(B) for each activation band.
    Points are numbered in evaluation order (random init = hollow, BO-proposed = filled),
    so one can see where the optimizer chose to explore vs exploit and where it is still
    uncertain."""
    import matplotlib.pyplot as plt
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

    X = np.array([[r["params"]["log2B"], r["params"]["act"]] for r in res])
    y = np.array([r["target"] for r in res])
    ymu, ysd = y.mean(), y.std() + 1e-9
    gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern(length_scale=[1.0, 1.0], length_scale_bounds=(0.5, 20.0), nu=2.5)
                                  + WhiteKernel(1e-3), normalize_y=False, n_restarts_optimizer=3,
                                  random_state=0)
    gp.fit(X, (y - ymu) / ysd)
    grid = np.linspace(*PBOUNDS["log2B"], 200)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for k, (ax, name) in enumerate(zip(axes, ACTIVATIONS)):
        Xg = np.column_stack([grid, np.full_like(grid, k + 0.5)])
        mu, sd = gp.predict(Xg, return_std=True)
        mu, sd = mu * ysd + ymu, sd * ysd
        ax.plot(grid, mu, "C0")
        ax.fill_between(grid, mu - 2 * sd, mu + 2 * sd, alpha=0.2, color="C0")
        for i, (x, t) in enumerate(zip(X, y)):
            if min(int(np.floor(x[1])), 2) == k:
                ax.scatter(x[0], t, s=40, facecolors="none" if i < init_points else "C3",
                           edgecolors="C3")
                ax.annotate(str(i + 1), (x[0], t), textcoords="offset points", xytext=(3, 3),
                            fontsize=7)
        ax.set_title(f"activation = {name}")
        ax.set_xticks(range(4, 11))
        ax.set_xticklabels([str(2 ** v) for v in range(4, 11)])
        ax.set_xlabel("B (log scale)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("val macro-F1  (GP mean ± 2σ)")
    fig.suptitle("BO surrogate view: hollow = random init, filled = BO proposals, number = order")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="results/bo")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--init_points", type=int, default=5)
    ap.add_argument("--n_iter", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--max_epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--table_from", default=None,
                    help="only rebuild results/bo/bo_progress_table.txt from an existing bo_results.json")
    args = ap.parse_args()
    if args.table_from:
        import json
        with open(args.table_from) as f:
            saved = json.load(f)
        out = os.path.join(os.path.dirname(args.table_from), "bo_progress_table.txt")
        print(write_progress_table(saved["res"], out, saved["params"]["init_points"]))
        print(f"saved {out}")
        return
    if args.quick:
        args.init_points, args.n_iter, args.max_epochs = 3, 4, 8
    os.makedirs(args.out_dir, exist_ok=True)

    Xtr, ytr, Xval, yval, Xte, yte = get_data(args)
    cfg = TrainConfig(hidden=args.hidden, lr=args.lr, max_epochs=args.max_epochs,
                      patience=args.patience, seed=args.seed)
    ev = Evaluator(Xtr, ytr, Xval, yval, cfg)

    opt = run_bo(make_black_box(ev), args.init_points, args.n_iter, args.seed)
    res = [{"target": float(r["target"]), "params": {k: float(v) for k, v in r["params"].items()}}
           for r in opt.res]
    for r in res:
        r["B"], r["act_name"] = decode_bo(r["params"]["log2B"], r["params"]["act"])
    best_raw = opt.max
    B, act = decode_bo(best_raw["params"]["log2B"], best_raw["params"]["act"])
    print(f"\n[BO] best: B={B}, activation={act}, val F1={best_raw['target']:.4f} "
          f"(raw params {best_raw['params']})")
    print(f"[BO] unique trainings: {ev.n_unique()}  (total black-box calls {len(ev.log)})")

    print("\n[BO] progress table:")
    print(write_progress_table(res, os.path.join(args.out_dir, "bo_progress_table.txt"), args.init_points))
    plot_progress(res, os.path.join(args.out_dir, "bo_progress.png"))
    try:
        plot_surrogate(res, os.path.join(args.out_dir, "bo_surrogate.png"), args.init_points)
    except Exception as e:  # e.g. too few points to fit a GP
        print("surrogate plot skipped:", e)

    epochs = ev.cache[(B, act)]["epoch"]
    print(f"\n[BO] retraining on train+val for {epochs} epochs")
    _, hist, test_f1 = final_train_and_test(Xtr, ytr, Xval, yval, Xte, yte, B, act, epochs, cfg)
    print(f"[BO] TEST macro-F1 = {test_f1:.4f}")
    from ga import plot_train_curve
    plot_train_curve(hist, test_f1, f"BO choice: B={B}, {act}",
                     os.path.join(args.out_dir, "bo_final_train_f1.png"))

    save_json({"res": res, "best": {"B": B, "act": act, "val_f1": float(best_raw["target"]),
                                    "raw": best_raw["params"]},
               "final": {"epochs": epochs, "train_f1_curve": hist["train_f1"], "test_f1": test_f1},
               "cache": {f"{k[0]}|{k[1]}": v for k, v in ev.cache.items()},
               "params": vars(args)},
              os.path.join(args.out_dir, "bo_results.json"))
    print(f"saved to {args.out_dir}/")


if __name__ == "__main__":
    main()

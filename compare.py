"""
Compare GA and BO after both have been run (reads results/ga/ga_results.json and
results/bo/bo_results.json).

  * table of chosen hyper-parameters, validation F1, test F1, #unique trainings
  * best-so-far validation F1 vs number of *unique* model trainings (equal-cost comparison)
  * non-standard plot: the hyper-parameter landscape both searches uncovered -
    every (B, activation) that was trained, coloured by validation F1, with marks for
    which method visited it.

Usage:  python compare.py --ga results/ga/ga_results.json --bo results/bo/bo_results.json
"""
import argparse
import json
import os

import numpy as np

from common import ACTIVATIONS


def load(p):
    with open(p) as f:
        return json.load(f)


def cache_items(res):
    out = []
    for k, v in res["cache"].items():
        B, a = k.split("|")
        out.append((int(B), a, v["f1"]))
    return out  # insertion order = order of first evaluation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ga", default="results/ga/ga_results.json")
    ap.add_argument("--bo", default="results/bo/bo_results.json")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    import matplotlib.pyplot as plt

    ga, bo = load(args.ga), load(args.bo)
    ga_items, bo_items = cache_items(ga), cache_items(bo)

    rows = [("GA", ga["final"]["B"], ga["final"]["act"], ga["best"]["fitness"],
             ga["final"]["test_f1"], len(ga_items)),
            ("BO", bo["best"]["B"], bo["best"]["act"], bo["best"]["val_f1"],
             bo["final"]["test_f1"], len(bo_items))]
    print(f"{'method':6s} {'B':>5s} {'act':>8s} {'val F1':>8s} {'test F1':>8s} {'#trainings':>11s}")
    for r in rows:
        print(f"{r[0]:6s} {r[1]:5d} {r[2]:>8s} {r[3]:8.4f} {r[4]:8.4f} {r[5]:11d}")

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, items in (("GA", ga_items), ("BO", bo_items)):
        f = np.maximum.accumulate([x[2] for x in items])
        ax.step(range(1, len(f) + 1), f, where="post", label=name, lw=2)
    ax.set_xlabel("number of unique model trainings (cost)")
    ax.set_ylabel("best validation macro-F1 so far")
    ax.set_title("GA vs BO at equal cost")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "compare_best_so_far.png"), dpi=150)
    plt.close(fig)

    # landscape plot
    allpts = {}
    for name, items in (("GA", ga_items), ("BO", bo_items)):
        for B, a, f in items:
            allpts.setdefault((B, a), {"f1": f, "by": set()})["by"].add(name)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    f1s = np.array([v["f1"] for v in allpts.values()])
    sc = None
    for (B, a), v in allpts.items():
        y = ACTIVATIONS.index(a)
        off = {frozenset({"GA"}): -0.15, frozenset({"BO"}): 0.15, frozenset({"GA", "BO"}): 0.0}[frozenset(v["by"])]
        mk = {frozenset({"GA"}): "o", frozenset({"BO"}): "s", frozenset({"GA", "BO"}): "*"}[frozenset(v["by"])]
        sc = ax.scatter(np.log2(B), y + off, c=[v["f1"]], cmap="plasma", vmin=f1s.min(), vmax=f1s.max(),
                        marker=mk, s=110 if mk == "*" else 60, edgecolors="k", linewidths=0.4)
    for mk, lab in (("o", "GA only"), ("s", "BO only"), ("*", "both")):
        ax.scatter([], [], marker=mk, c="w", edgecolors="k", label=lab)
    fig.colorbar(sc, ax=ax, label="validation macro-F1")
    ax.set_yticks(range(3))
    ax.set_yticklabels(ACTIVATIONS)
    ax.set_xticks(range(4, 11))
    ax.set_xticklabels([str(2 ** k) for k in range(4, 11)])
    ax.set_xlabel("mini-batch size B (log scale)")
    ax.set_title("Hyper-parameter landscape uncovered by GA and BO")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "compare_landscape.png"), dpi=150)
    plt.close(fig)
    print(f"plots saved to {args.out_dir}/")


if __name__ == "__main__":
    main()

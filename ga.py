"""
Part 1 - Genetic Algorithm for (mini-batch size B, hidden activation).

  * Encoding   : 12-bit binary chromosome
                   bits 0..9  -> B on a log2 scale: B = round(2 ** (4 + 6 * v / 1023)),  v in [0, 1023]
                                 (v=0 -> 16, v=1023 -> 1024, so both bounds are reachable)
                   bits 10..11 -> activation code {00: relu, 01: sigmoid, 10: tanh};
                                 11 is invalid and is *repaired* to a uniformly random valid code
  * Selection  : roulette wheel (fitness-proportional), optional windowing f - min(f) + eps
  * Crossover  : one-point crossover, cut point uniform in 1..L-1
  * Mutation   : independent bit flips with probability pm
  * Survivors  : age-based replacement - every generation all members age by one and the
                 n_offspring OLDEST members are replaced by the new children
                 (ties broken by lower fitness). Each individual therefore lives
                 ceil(pop_size / n_offspring) generations regardless of its fitness.

No GA library is used.

Usage:
    python ga.py --data_dir data --pop_size 10 --generations 10 --n_offspring 4
    python ga.py --synthetic --quick           # fast smoke test without the dataset
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from common import (ACTIVATIONS, B_MAX, B_MIN, Evaluator, TrainConfig, final_train_and_test,
                    get_data, save_json)

N_B_BITS = 10
N_ACT_BITS = 2
L = N_B_BITS + N_ACT_BITS


# --------------------------------------------------------------------------------------
# Encoding / decoding
# --------------------------------------------------------------------------------------
def bits_to_int(bits):
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def int_to_bits(v, n):
    return np.array([(v >> (n - 1 - i)) & 1 for i in range(n)], dtype=np.int8)


def decode_B(bits):
    v = bits_to_int(bits[:N_B_BITS])
    B = int(round(2 ** (np.log2(B_MIN) + (np.log2(B_MAX) - np.log2(B_MIN)) * v / (2 ** N_B_BITS - 1))))
    return int(np.clip(B, B_MIN, B_MAX))


def decode(chrom):
    act_code = bits_to_int(chrom[N_B_BITS:])
    if act_code >= len(ACTIVATIONS):
        raise ValueError("invalid activation code - chromosome must be repaired first")
    return decode_B(chrom), ACTIVATIONS[act_code]


def repair(chrom, rng):
    """Edge case: 2 bits encode 4 codes but there are only 3 activations.
    Code 3 (bits 11) is replaced by a uniformly random valid code, so no
    activation is favoured (mapping 11 -> relu would bias the search)."""
    chrom = chrom.copy()
    if bits_to_int(chrom[N_B_BITS:]) >= len(ACTIVATIONS):
        chrom[N_B_BITS:] = int_to_bits(int(rng.integers(len(ACTIVATIONS))), N_ACT_BITS)
    return chrom


def random_chrom(rng):
    return repair(rng.integers(0, 2, L).astype(np.int8), rng)


# --------------------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------------------
def roulette_probs(fitness, scaling="window", eps=1e-3):
    """Selection probabilities of the roulette wheel.
    Edge cases: all-equal / all-zero fitness -> uniform; negative values impossible after
    windowing; NaN fitness treated as 0."""
    f = np.nan_to_num(np.asarray(fitness, dtype=float), nan=0.0)
    f = np.maximum(f, 0.0)
    if scaling == "window":
        f = f - f.min() + eps
    elif scaling != "none":
        raise ValueError(scaling)
    s = f.sum()
    if s <= 0:
        return np.full(len(f), 1.0 / len(f))
    return f / s


def roulette_select(probs, rng):
    """Spin the wheel once: cumulative sum + one uniform random number."""
    r = rng.random()
    idx = int(np.searchsorted(np.cumsum(probs), r, side="right"))
    return min(idx, len(probs) - 1)  # guards against cumsum rounding to 0.9999999


def one_point_crossover(p1, p2, rng, pc=0.9):
    if rng.random() >= pc:
        return p1.copy(), p2.copy(), None
    cut = int(rng.integers(1, L))  # 1..L-1 -> both children receive genes from both parents
    c1 = np.concatenate([p1[:cut], p2[cut:]])
    c2 = np.concatenate([p2[:cut], p1[cut:]])
    return c1, c2, cut


def mutate(chrom, rng, pm):
    flips = rng.random(L) < pm
    out = chrom.copy()
    out[flips] ^= 1
    return out


def age_based_replacement(ages, fitness, n_replace):
    """Indices of the members that die: the n_replace OLDEST (ties -> lower fitness first)."""
    order = np.lexsort((np.asarray(fitness), -np.asarray(ages)))  # primary: age desc, then fitness asc
    return order[:n_replace]


# --------------------------------------------------------------------------------------
# GA main loop
# --------------------------------------------------------------------------------------
def run_ga(fitness_fn, pop_size=10, generations=10, n_offspring=4, pc=0.9, pm=None,
           scaling="window", seed=0, verbose=True):
    """fitness_fn(B, act) -> float. Returns a dict with full per-generation history."""
    if not (1 <= n_offspring <= pop_size):
        raise ValueError("need 1 <= n_offspring <= pop_size")
    if pop_size < 2:
        raise ValueError("pop_size must be >= 2 for crossover")
    pm = 1.0 / L if pm is None else pm
    rng = np.random.default_rng(seed)

    pop = [random_chrom(rng) for _ in range(pop_size)]
    ages = np.zeros(pop_size, dtype=int)
    ids = list(range(pop_size))
    parents_of = {i: None for i in ids}
    next_id = pop_size
    fit = np.array([fitness_fn(*decode(c)) for c in pop])

    history = []

    def snapshot(gen):
        members = [{"id": ids[i], "B": decode(pop[i])[0], "act": decode(pop[i])[1],
                    "age": int(ages[i]), "fitness": float(fit[i]),
                    "chrom": "".join(map(str, pop[i])), "parents": parents_of[ids[i]]}
                   for i in range(pop_size)]
        history.append({"generation": gen, "avg": float(fit.mean()), "max": float(fit.max()),
                        "min": float(fit.min()), "members": members})
        if verbose:
            b = int(np.argmax(fit))
            print(f"[GA] gen {gen:3d}  avg {fit.mean():.4f}  max {fit.max():.4f}  "
                  f"best = (B={decode(pop[b])[0]}, {decode(pop[b])[1]})  ages={ages.tolist()}",
                  flush=True)

    snapshot(0)
    for gen in range(1, generations + 1):
        probs = roulette_probs(fit, scaling)
        children, child_parents = [], []
        while len(children) < n_offspring:
            i, j = roulette_select(probs, rng), roulette_select(probs, rng)
            c1, c2, _ = one_point_crossover(pop[i], pop[j], rng, pc)
            for c in (c1, c2):
                if len(children) < n_offspring:
                    children.append(repair(mutate(c, rng, pm), rng))
                    child_parents.append((ids[i], ids[j]))
        child_fit = np.array([fitness_fn(*decode(c)) for c in children])

        ages += 1  # everybody gets one generation older
        dead = age_based_replacement(ages, fit, n_offspring)
        for k, d in enumerate(dead):
            pop[d] = children[k]
            fit[d] = child_fit[k]
            ages[d] = 0
            ids[d] = next_id
            parents_of[next_id] = child_parents[k]
            next_id += 1
        snapshot(gen)

    last = history[-1]["members"]
    best = max(last, key=lambda m: m["fitness"])
    return {"history": history, "best": best,
            "params": dict(pop_size=pop_size, generations=generations, n_offspring=n_offspring,
                           pc=pc, pm=pm, scaling=scaling, seed=seed)}


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------
def plot_fitness(res, path):
    import matplotlib.pyplot as plt
    g = [h["generation"] for h in res["history"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(g, [h["max"] for h in res["history"]], "o-", label="highest fitness")
    ax.plot(g, [h["avg"] for h in res["history"]], "s-", label="average fitness")
    ax.fill_between(g, [h["min"] for h in res["history"]], [h["max"] for h in res["history"]],
                    alpha=0.15, label="min-max range")
    ax.set_xlabel("generation")
    ax.set_ylabel("fitness = validation macro-F1")
    ax.set_title("GA: population fitness per generation")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_population_map(res, path):
    """Non-standard plot: every member of every generation placed at (generation, log2 B),
    marker = activation, colour = age, size = fitness, grey lines = parent -> child links.
    Shows how the population migrates through hyper-parameter space and how the age-based
    replacement continuously turns over the population."""
    import matplotlib.pyplot as plt
    markers = {"relu": "o", "sigmoid": "^", "tanh": "s"}
    fig, ax = plt.subplots(figsize=(9, 5))
    pos = {}
    hist = res["history"]
    fits = np.array([m["fitness"] for h in hist for m in h["members"]])
    fmin, fmax = fits.min(), fits.max() + 1e-9
    max_age = max(m["age"] for h in hist for m in h["members"]) or 1
    sc = None
    # (generation, id) -> plotted (x, y); members are spread horizontally inside their generation
    xy = {}
    for h in hist:
        ms = sorted(h["members"], key=lambda m: (ACTIVATIONS.index(m["act"]), m["B"]))
        jit = np.linspace(-0.3, 0.3, len(ms)) if len(ms) > 1 else [0.0]
        for k, m in enumerate(ms):
            xy[(h["generation"], m["id"])] = (h["generation"] + jit[k], np.log2(m["B"]))
    for h in hist:  # genealogy: line from each parent (previous generation) to the newborn child
        g = h["generation"]
        for m in h["members"]:
            if m["parents"] and m["age"] == 0:
                cx, cy = xy[(g, m["id"])]
                for p in set(m["parents"]):
                    if (g - 1, p) in xy:
                        px, py = xy[(g - 1, p)]
                        ax.plot([px, cx], [py, cy], color="0.75", lw=0.6, zorder=0)
    for act, mk in markers.items():
        xs, ys, cs, ss = [], [], [], []
        for h in hist:
            for m in h["members"]:
                if m["act"] != act:
                    continue
                x, y = xy[(h["generation"], m["id"])]
                xs.append(x)
                ys.append(y)
                cs.append(m["age"])
                ss.append(20 + 180 * (m["fitness"] - fmin) / (fmax - fmin))
        if xs:
            sc = ax.scatter(xs, ys, c=cs, s=ss, marker=mk, cmap="viridis", vmin=0, vmax=max_age,
                            edgecolors="k", linewidths=0.4, label=act)
    if sc is not None:
        fig.colorbar(sc, ax=ax, label="age (generations survived)")
    ax.set_yticks(range(4, 11))
    ax.set_yticklabels([str(2 ** k) for k in range(4, 11)])
    ax.set_xlabel("generation")
    ax.set_ylabel("mini-batch size B (log scale)")
    ax.set_title("GA population map (marker size = fitness, lines = parent→child)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_train_curve(hist, test_f1, title, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hist["epoch"], hist["train_f1"], "o-")
    ax.set_xlabel("epoch")
    ax.set_ylabel("training macro-F1 (train+val set)")
    ax.set_title(f"{title}  (test F1 = {test_f1:.4f})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="results/ga")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic data (no dataset needed)")
    ap.add_argument("--quick", action="store_true", help="tiny budget for a smoke test")
    ap.add_argument("--pop_size", type=int, default=10)
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--n_offspring", type=int, default=4)
    ap.add_argument("--pc", type=float, default=0.9)
    ap.add_argument("--pm", type=float, default=None, help="bit-flip prob (default 1/L)")
    ap.add_argument("--scaling", default="window", choices=["window", "none"])
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--max_epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.quick:
        args.pop_size, args.generations, args.n_offspring, args.max_epochs = 6, 3, 2, 8
    os.makedirs(args.out_dir, exist_ok=True)

    Xtr, ytr, Xval, yval, Xte, yte = get_data(args)
    cfg = TrainConfig(hidden=args.hidden, lr=args.lr, max_epochs=args.max_epochs,
                      patience=args.patience, seed=args.seed)
    ev = Evaluator(Xtr, ytr, Xval, yval, cfg)

    res = run_ga(ev, args.pop_size, args.generations, args.n_offspring, args.pc, args.pm,
                 args.scaling, args.seed)
    best = res["best"]
    print(f"\n[GA] best in last generation: B={best['B']}, activation={best['act']}, "
          f"val F1={best['fitness']:.4f}")
    print(f"[GA] unique trainings: {ev.n_unique()}  (total fitness calls {len(ev.log)})")

    plot_fitness(res, os.path.join(args.out_dir, "ga_fitness.png"))
    plot_population_map(res, os.path.join(args.out_dir, "ga_population_map.png"))

    epochs = ev.cache[(best["B"], best["act"])]["epoch"]
    print(f"\n[GA] retraining on train+val for {epochs} epochs (converged epoch during search)")
    _, hist, test_f1 = final_train_and_test(Xtr, ytr, Xval, yval, Xte, yte, best["B"], best["act"],
                                           epochs, cfg)
    print(f"[GA] TEST macro-F1 = {test_f1:.4f}")
    plot_train_curve(hist, test_f1, f"GA choice: B={best['B']}, {best['act']}",
                     os.path.join(args.out_dir, "ga_final_train_f1.png"))

    res["final"] = {"B": best["B"], "act": best["act"], "epochs": epochs,
                    "train_f1_curve": hist["train_f1"], "test_f1": test_f1}
    res["cache"] = {f"{k[0]}|{k[1]}": v for k, v in ev.cache.items()}
    save_json(res, os.path.join(args.out_dir, "ga_results.json"))
    print(f"saved to {args.out_dir}/")


if __name__ == "__main__":
    main()

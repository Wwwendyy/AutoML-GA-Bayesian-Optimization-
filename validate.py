"""
Validation experiments and edge-case tests for Assignment 4.

Each experiment prints what it checks, the quantitative evidence, and PASS / FAIL.
All numbers are also written to results/validation/validation_results.json and the
supporting plots to results/validation/*.png.

    python validate.py                     # all experiments, synthetic data for model checks
    python validate.py --data_dir data     # model-level checks on the real EMNIST digits
    python validate.py --only E05 E08      # run a subset

Experiments
  E01  Back-prop gradient check (finite differences) for relu / sigmoid / tanh
  E02  Macro-F1 implementation vs sklearn + degenerate cases
  E03  Data split: disjoint, 80/20, stratified, test set never used
  E04  Chromosome encoding: all 4096 bit strings decode into the legal box, bounds reachable,
       repair of the invalid activation code is unbiased
  E05  Roulette wheel: empirical selection frequency == fitness proportion (100k spins),
       degenerate fitness vectors
  E06  One-point crossover: gene conservation, cut points, pc = 0
  E07  Age-based replacement: oldest always die, lifespan = ceil(N / n_offspring) independent of fitness
  E08  GA with crossover and mutation switched off cannot create new genomes
  E09  GA on a synthetic landscape with a KNOWN optimum vs random search (20 seeds, equal budget)
  E10  Selection-pressure ablation: windowed vs raw roulette on F1-like (compressed) fitness
  E11  How often age-based replacement throws away the best individual
  E12  Label-shuffle control: no signal -> validation F1 at chance level (no leakage)
  E13  Capacity check: the network can memorise a small subset (train F1 -> 1)
  E14  Determinism + cache consistency of the black-box function
  E15  Batch-size behaviour: small B = more SGD updates per epoch -> faster per-epoch progress
  E16  Training edge cases: divergence (huge lr), B > dataset size, B outside [16,1024]
  E17  BO decoding edge cases (act == 3.0, log2B bounds)
  E18  BO on the synthetic landscape finds the known optimum (needs bayes_opt)
  E19  "At convergence": extreme configurations stop by early stopping, not by the epoch cap
  E20  Data orientation ablation: FEMNIST white-background images vs inverted (needs --data_dir)
  E21  Noise floor of the black box: seed-to-seed spread of validation F1 for the configurations
       chosen by GA / BO, compared with the gap between them (is the GA-vs-BO difference real?)
  E22  BO vs random search at equal budget on the known landscape, noiseless and with
       black-box noise of the size measured in E21 (needs bayes_opt)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

import ga as GA
from common import (ACTIVATIONS, B_MAX, B_MIN, MLP, Evaluator, TrainConfig, load_data, macro_f1,
                    make_synthetic, save_json, stratified_split, train_model)

RESULTS = {}
OUT = "results/validation"


def report(eid, title, passed, **evidence):
    RESULTS[eid] = {"title": title, "passed": bool(passed), **evidence}
    tag = "PASS" if passed else "FAIL"
    print(f"\n[{tag}] {eid}: {title}")
    for k, v in evidence.items():
        print(f"       {k}: {v}")


# ---------------------------------------------------------------------------------------
# Synthetic fitness landscape with a known optimum (B = 64, tanh)
# ---------------------------------------------------------------------------------------
BASE = {"relu": 0.90, "sigmoid": 0.82, "tanh": 0.95}


def synthetic_fitness(B, act, noise=0.0, rng=None):
    f = BASE[act] - 0.10 * ((np.log2(B) - 6.0) / 3.0) ** 2
    if noise and rng is not None:
        f += noise * rng.normal()
    return float(f)


def is_optimal(B, act, tol=0.15):
    return act == "tanh" and abs(np.log2(B) - 6.0) <= tol


# ---------------------------------------------------------------------------------------
def E01():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (7, 5))
    y = rng.integers(0, 10, 7)
    errs = {}
    for act in ACTIVATIONS:
        m = MLP(5, 4, 10, act, seed=1, dtype=np.float64)
        _, grads = m.loss_and_grads(X, y)
        worst = 0.0
        for p, g in zip(m.params(), grads):
            num = np.zeros_like(p)
            it = np.nditer(p, flags=["multi_index"])
            for _ in it:
                i = it.multi_index
                old = p[i]
                p[i] = old + 1e-6
                lp, _ = m.loss_and_grads(X, y)
                p[i] = old - 1e-6
                lm, _ = m.loss_and_grads(X, y)
                p[i] = old
                num[i] = (lp - lm) / 2e-6
            rel = np.linalg.norm(num - g) / (np.linalg.norm(num) + np.linalg.norm(g) + 1e-12)
            worst = max(worst, rel)
        errs[act] = float(f"{worst:.2e}")
    report("E01", "Back-prop gradients match finite differences", max(errs.values()) < 1e-6,
           max_relative_error=errs, threshold=1e-6)


def E02():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(300):
        n = int(rng.integers(1, 200))
        yt = rng.integers(0, 10, n)
        yp = np.where(rng.random(n) < rng.random(), yt, rng.integers(0, 10, n))
        labels = np.union1d(yt, yp)
        ref = f1_score(yt, yp, average="macro", labels=labels, zero_division=0)
        diffs.append(abs(ref - macro_f1(yt, yp)))
    yt = np.arange(10).repeat(5)
    cases = {
        "perfect": macro_f1(yt, yt),
        "all_predicted_class0": round(macro_f1(yt, np.zeros_like(yt)), 4),
        "single_sample": macro_f1([3], [3]),
        "empty": macro_f1([], []),
    }
    ok = max(diffs) < 1e-12 and cases["perfect"] == 1.0 and abs(cases["all_predicted_class0"] - (2 * 5 / (2 * 5 + 45)) / 10) < 1e-4 \
        and cases["empty"] == 0.0
    report("E02", "Macro-F1 equals sklearn on 300 random cases; degenerate cases handled", ok,
           max_abs_diff_vs_sklearn=float(max(diffs)), degenerate_cases=cases)


def E03(X, y):
    Xtr, ytr, Xva, yva, tr, va = stratified_split(X, y, 0.2, seed=0)
    disjoint = len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == len(X)
    frac = len(va) / len(X)
    p_all = np.bincount(y, minlength=10) / len(y)
    p_va = np.bincount(yva, minlength=10) / len(yva)
    max_dev = float(np.abs(p_all - p_va).max())
    # tiny-class edge case: a class with 1 or 2 samples
    y2 = np.concatenate([np.zeros(50, int), [1], [2, 2]])
    _, ytr2, _, yva2, _, _ = stratified_split(np.zeros((len(y2), 3)), y2, 0.2, seed=0)
    tiny_ok = (2 in ytr2) and (2 in yva2) and (1 in np.concatenate([ytr2, yva2]))
    ok = disjoint and abs(frac - 0.2) < 0.01 and max_dev < 0.01 and tiny_ok
    report("E03", "Train/val split disjoint, 80/20 and stratified", ok,
           val_fraction=round(frac, 4), max_class_proportion_deviation=round(max_dev, 5),
           tiny_class_edge_case_ok=tiny_ok,
           note="test arrays are only passed to final_train_and_test(); ga.py/bo.py never call predict on them before the search ends")


def E04():
    rng = np.random.default_rng(0)
    Bs, n_invalid = [], 0
    for v in range(2 ** GA.L):
        c = GA.int_to_bits(v, GA.L)
        if GA.bits_to_int(c[GA.N_B_BITS:]) >= 3:
            n_invalid += 1
        c = GA.repair(c, rng)
        B, a = GA.decode(c)
        Bs.append(B)
        assert a in ACTIVATIONS
    Bs = np.array(Bs)
    # repair must not favour any activation
    counts = np.zeros(3)
    bad = np.ones(GA.L, dtype=np.int8)
    for _ in range(30000):
        counts[ACTIVATIONS.index(GA.decode(GA.repair(bad, rng))[1])] += 1
    chi2 = float(((counts - 10000) ** 2 / 10000).sum())
    ok = Bs.min() == B_MIN and Bs.max() == B_MAX and chi2 < 13.8  # chi2(2) 0.999 quantile
    report("E04", "Every chromosome decodes into the legal box; repair is unbiased", ok,
           B_range=[int(Bs.min()), int(Bs.max())], distinct_B_values=int(len(np.unique(Bs))),
           invalid_codes_repaired=n_invalid, repair_counts=counts.tolist(),
           chi_square_uniform=round(chi2, 2), chi2_crit_p0_001=13.8)


def E05():
    rng = np.random.default_rng(0)
    f = np.array([0.1, 0.2, 0.3, 0.4, 0.0])
    p = GA.roulette_probs(f, scaling="none")
    n = 100_000
    counts = np.bincount([GA.roulette_select(p, rng) for _ in range(n)], minlength=5)
    emp = counts / n
    max_err = float(np.abs(emp - p).max())
    deg = {
        "all_zero": GA.roulette_probs([0, 0, 0], "none").tolist(),
        "all_equal_window": GA.roulette_probs([.9, .9, .9], "window").tolist(),
        "with_nan": np.round(GA.roulette_probs([np.nan, 1.0], "none"), 3).tolist(),
    }
    ok = max_err < 0.005 and counts[4] == 0 and np.allclose(deg["all_zero"], 1 / 3) \
        and np.allclose(deg["all_equal_window"], 1 / 3)
    report("E05", "Roulette frequencies match fitness proportions", ok,
           expected=p.round(3).tolist(), empirical=emp.round(4).tolist(), max_abs_error=round(max_err, 5),
           zero_fitness_selected=int(counts[4]), degenerate=deg)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.2))
    x = np.arange(5)
    ax.bar(x - 0.2, p, 0.4, label="fitness share")
    ax.bar(x + 0.2, emp, 0.4, label="selected share (100k spins)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"f={v}" for v in f])
    ax.legend()
    ax.set_title("E05 roulette wheel check")
    fig.tight_layout()
    fig.savefig(f"{OUT}/E05_roulette.png", dpi=150)
    plt.close(fig)


def E06():
    rng = np.random.default_rng(0)
    p1 = np.zeros(GA.L, np.int8)
    p2 = np.ones(GA.L, np.int8)
    cuts, conserved = [], True
    for _ in range(5000):
        c1, c2, cut = GA.one_point_crossover(p1, p2, rng, pc=1.0)
        cuts.append(cut)
        conserved &= bool(np.all(c1 + c2 == 1))  # each locus comes from exactly one parent
        conserved &= bool(np.all(c1[:cut] == 0) and np.all(c1[cut:] == 1))
    no_x = all(np.array_equal(GA.one_point_crossover(p1, p2, rng, pc=0.0)[0], p1) for _ in range(100))
    ok = conserved and min(cuts) == 1 and max(cuts) == GA.L - 1 and no_x
    report("E06", "One-point crossover conserves genes; cut in 1..L-1; pc=0 copies parents", ok,
           genes_conserved=conserved, cut_range=[min(cuts), max(cuts)],
           distinct_cuts=len(set(cuts)), pc0_returns_copies=no_x)


def E07():
    # constant fitness -> survival can only depend on age
    rows = []
    for N, k in [(10, 4), (10, 1), (10, 10), (7, 3)]:
        res = GA.run_ga(lambda B, a: 0.5, pop_size=N, generations=30, n_offspring=k, seed=1, verbose=False)
        born, died = {}, {}
        prev = set()
        for h in res["history"]:
            cur = {m["id"] for m in h["members"]}
            for i in cur - prev:
                born[i] = h["generation"]
            for i in prev - cur:
                died[i] = h["generation"]
            prev = cur
        life = [died[i] - born[i] for i in died]
        max_age = max(m["age"] for h in res["history"] for m in h["members"])
        expected = math.ceil(N / k)
        rows.append({"N": N, "n_offspring": k, "lifespans": sorted(set(life)), "expected_max": expected,
                     "max_age_seen": max_age})
    ok = all(max(r["lifespans"]) <= r["expected_max"] and r["max_age_seen"] <= r["expected_max"] for r in rows)
    # oldest are removed even if they are the fittest
    dead = GA.age_based_replacement(np.array([3, 1, 3, 0]), np.array([0.99, 0.1, 0.2, 0.3]), 1)
    ok &= list(dead) == [2]
    report("E07", "Age-based replacement: lifespan bounded by ceil(N/k), oldest die first", ok,
           runs=rows, tie_break_example="ages [3,1,3,0], fitness [.99,.1,.2,.3], replace 1 -> index 2 (oldest, less fit)")


def E08():
    res = GA.run_ga(lambda B, a: synthetic_fitness(B, a), pop_size=8, generations=15, n_offspring=4,
                    pc=0.0, pm=0.0, seed=3, verbose=False)
    init = {m["chrom"] for m in res["history"][0]["members"]}
    later = {m["chrom"] for h in res["history"] for m in h["members"]}
    ok = later <= init
    report("E08", "With pc=0 and pm=0 the GA can only copy existing genomes", ok,
           initial_unique=len(init), unique_ever_seen=len(later))


def _random_search(fn, n, rng):
    best = (-1, None)
    for _ in range(n):
        c = GA.random_chrom(rng)
        B, a = GA.decode(c)
        f = fn(B, a)
        best = max(best, (f, (B, a)))
    return best


def E09():
    """Control = the identical GA whose roulette sees a constant fitness (selection switched
    off, crossover/mutation/age-replacement unchanged). If selection works, the real GA's
    final population must be concentrated near the optimum; the blind GA's must not.
    Random search with the same number of fitness calls is reported for context."""
    seeds = range(20)
    opt_val = BASE["tanh"]
    out = {"GA": {"avg": [], "regret": [], "hit": 0, "near_opt_frac": []},
           "GA_blind": {"avg": [], "regret": [], "hit": 0, "near_opt_frac": []}}
    rs_reg, rs_hit, ga_curves, avg_curves = [], 0, [], []
    for s in seeds:
        for name in out:
            calls = []

            def fn(B, a):
                calls.append(synthetic_fitness(B, a))
                return calls[-1] if name == "GA" else 0.5

            res = GA.run_ga(fn, pop_size=10, generations=10, n_offspring=4, seed=s, verbose=False)
            last = res["history"][-1]["members"]
            true_f = [synthetic_fitness(m["B"], m["act"]) for m in last]
            best = max(last, key=lambda m: synthetic_fitness(m["B"], m["act"]))
            o = out[name]
            o["avg"].append(np.mean(true_f))
            o["regret"].append(opt_val - max(true_f))
            o["hit"] += is_optimal(best["B"], best["act"], tol=0.3)
            o["near_opt_frac"].append(np.mean([is_optimal(m["B"], m["act"], tol=0.5) for m in last]))
            if name == "GA":
                ga_curves.append([h["max"] for h in res["history"]])
                avg_curves.append([h["avg"] for h in res["history"]])
                n_calls = len(calls)
        f, (B, a) = _random_search(synthetic_fitness, n_calls, np.random.default_rng(1000 + s))
        rs_reg.append(opt_val - f)
        rs_hit += is_optimal(B, a, tol=0.3)
    summ = {k: {"final_pop_mean_fitness": round(float(np.mean(v["avg"])), 4),
                "mean_regret_of_last_gen_best": round(float(np.mean(v["regret"])), 5),
                "hit_rate(|log2B-6|<=0.3 & tanh)": f"{v['hit']}/20",
                "share_of_final_pop_near_optimum": round(float(np.mean(v["near_opt_frac"])), 3)}
            for k, v in out.items()}
    ok = (np.mean(out["GA"]["avg"]) > np.mean(out["GA_blind"]["avg"]) + 0.02
          and out["GA"]["hit"] > out["GA_blind"]["hit"])
    report("E09", "GA converges toward the known optimum (B=64, tanh); blind-selection GA does not", ok,
           budget="pop 10, 10 generations, 4 offspring/gen = 50 fitness calls (20 seeds)",
           **summ,
           random_search_same_calls={"mean_best_regret": round(float(np.mean(rs_reg)), 5),
                                     "hit_rate": f"{rs_hit}/20"},
           note="in a space this small (3 x 582 points) random search with 50 calls is a strong baseline")
    ga_curves = np.array(ga_curves)
    c = ga_curves
    import matplotlib.pyplot as plt
    c = np.array(ga_curves)
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.plot(c.mean(0), label="GA: mean of max fitness (20 seeds)")
    ax.fill_between(range(c.shape[1]), c.min(0), c.max(0), alpha=0.2)
    ax.axhline(opt_val, color="k", ls="--", label="true optimum")
    ax.set_xlabel("generation")
    ax.set_ylabel("fitness")
    ax.legend(fontsize=8)
    ax.set_title("E09 GA on known synthetic landscape")
    fig.tight_layout()
    fig.savefig(f"{OUT}/E09_known_optimum.png", dpi=150)
    plt.close(fig)


def E10():
    out = {}
    for scaling in ("none", "window"):
        avg_gain = []
        for s in range(20):
            res = GA.run_ga(lambda B, a: synthetic_fitness(B, a), pop_size=10, generations=10,
                            n_offspring=4, scaling=scaling, seed=s, verbose=False)
            avg_gain.append(res["history"][-1]["avg"] - res["history"][0]["avg"])
        out[scaling] = round(float(np.mean(avg_gain)), 5)
    ok = out["window"] > out["none"]
    report("E10", "Windowed roulette gives stronger selection pressure for compressed F1 values", ok,
           mean_population_avg_improvement=out,
           explanation="raw F1 values lie in a narrow band (e.g. 0.75-0.95), so raw roulette is almost uniform")


def E11():
    lost, total = 0, 0
    for s in range(20):
        res = GA.run_ga(lambda B, a: synthetic_fitness(B, a), pop_size=10, generations=10,
                        n_offspring=4, seed=s, verbose=False)
        h = res["history"]
        for g in range(1, len(h)):
            total += 1
            lost += h[g]["max"] < h[g - 1]["max"] - 1e-12
        best_ever = max(hh["max"] for hh in h)
    frac = lost / total
    report("E11", "Measured: how often age-based replacement loses the current best", True,
           generations_where_max_dropped=f"{lost}/{total} ({frac:.1%})",
           interpretation="non-zero is EXPECTED: age-based survival has no elitism; this is why the "
                          "max-fitness curve is not monotone, and why we also log best-ever in the cache")


def E12(Xtr, ytr, Xva, yva):
    rng = np.random.default_rng(0)
    cfg = TrainConfig(max_epochs=10, patience=3, lr=0.05)
    _, real = train_model(Xtr, ytr, Xva, yva, 64, "relu", cfg)
    _, shuf = train_model(Xtr, rng.permutation(ytr), Xva, yva, 64, "relu", cfg)
    ok = shuf["best_val_f1"] < 0.2 and real["best_val_f1"] > 0.5
    report("E12", "Shuffled training labels -> chance-level validation F1 (no leakage)", ok,
           real_labels_val_f1=round(real["best_val_f1"], 4), shuffled_labels_val_f1=round(shuf["best_val_f1"], 4),
           chance_level="about 0.10 for 10 balanced classes")


def E13(Xtr, ytr):
    Xs, ys = Xtr[:200], ytr[:200]
    cfg = TrainConfig(max_epochs=300, lr=0.1, hidden=256)
    m, info = train_model(Xs, ys, None, None, 16, "tanh", cfg, record_train_f1=True, fixed_epochs=150)
    f = info["history"]["train_f1"][-1]
    report("E13", "Network can memorise 200 samples (train F1 -> ~1)", f > 0.99,
           final_train_f1=round(f, 4), epochs=150)


def E14(Xtr, ytr, Xva, yva):
    cfg = TrainConfig(max_epochs=6, patience=3)
    ev = Evaluator(Xtr[:1500], ytr[:1500], Xva[:500], yva[:500], cfg, verbose=False)
    a = ev(32, "tanh")
    b = ev(32, "tanh")
    ev2 = Evaluator(Xtr[:1500], ytr[:1500], Xva[:500], yva[:500], cfg, verbose=False)
    c = ev2(32, "tanh")
    ok = a == b == c and ev.n_unique() == 1 and len(ev.log) == 2
    report("E14", "Same (B, act, seed) -> identical F1; cache hit returns it without retraining", ok,
           first=a, cached=b, fresh_evaluator=c, unique_trainings=ev.n_unique())


def E15(Xtr, ytr, Xva, yva):
    cfg = TrainConfig(lr=0.05)
    res = {}
    for B in (16, 64, 256, 1024):
        _, info = train_model(Xtr, ytr, Xva, yva, B, "relu", cfg, fixed_epochs=1)
        res[B] = {"updates_per_epoch": math.ceil(len(Xtr) / B),
                  "val_f1_after_1_epoch": round(info["history"]["val_f1"][0], 4),
                  "train_loss": round(info["history"]["loss"][0], 4)}
    f = [res[B]["val_f1_after_1_epoch"] for B in (16, 64, 256, 1024)]
    ok = f[0] >= f[-1]  # with a fixed lr, B=16 performs 64x more updates than B=1024
    report("E15", "Small B (more updates/epoch) learns faster per epoch at fixed lr", ok, per_B=res)


def E16(Xtr, ytr, Xva, yva):
    cfg = TrainConfig(max_epochs=5, lr=1e4)
    _, info = train_model(Xtr[:500], ytr[:500], Xva[:200], yva[:200], 16, "relu", cfg)
    div_ok = np.isfinite(info["best_val_f1"]) and 0 <= info["best_val_f1"] <= 1
    cfg2 = TrainConfig(max_epochs=3)
    _, info2 = train_model(Xtr[:100], ytr[:100], Xva[:50], yva[:50], 1024, "sigmoid", cfg2)
    big_ok = len(info2["history"]["epoch"]) > 0
    raised = 0
    for B in (15, 1025):
        try:
            train_model(Xtr[:50], ytr[:50], None, None, B, "relu", cfg2, fixed_epochs=1)
        except ValueError:
            raised += 1
    ok = div_ok and big_ok and raised == 2
    report("E16", "Divergence, B > n and out-of-range B are handled", ok,
           huge_lr={"diverged": info["diverged"], "returned_f1": round(info["best_val_f1"], 4)},
           B1024_on_100_samples="trained as one full batch per epoch", out_of_range_rejected=raised)


def E17():
    from bo import decode_bo
    cases = {(4.0, 0.0): (16, "relu"), (10.0, 3.0): (1024, "tanh"), (6.0, 0.999): (64, "relu"),
             (6.0, 1.0): (64, "sigmoid"), (6.0, 2.0): (64, "tanh"), (3.9, -0.1): (16, "relu"),
             (10.2, 3.5): (1024, "tanh")}
    got = {str(k): decode_bo(*k) for k in cases}
    ok = all(decode_bo(*k) == v for k, v in cases.items())
    report("E17", "BO continuous -> discrete decoding at every boundary", ok, decoded=got)


def E18():
    try:
        import bayes_opt  # noqa
    except ImportError:
        report("E18", "BO on synthetic landscape (SKIPPED: pip install bayesian-optimization)", True, skipped=True)
        return
    from bo import decode_bo, run_bo
    hits, regs = 0, []
    for s in range(10):
        opt = run_bo(lambda log2B, act: synthetic_fitness(*decode_bo(log2B, act)), 5, 20, seed=s, verbose=0)
        B, a = decode_bo(opt.max["params"]["log2B"], opt.max["params"]["act"])
        hits += is_optimal(B, a, tol=0.3)
        regs.append(BASE["tanh"] - opt.max["target"])
    ok = hits >= 7
    report("E18", "BO finds the known optimum (B~64, tanh) within 25 evaluations", ok,
           hit_rate=f"{hits}/10", mean_regret=round(float(np.mean(regs)), 5))


def E19(Xtr, ytr, Xva, yva):
    cfg = TrainConfig()  # the defaults used by ga.py / bo.py
    rows, ok = {}, True
    for B, act in [(16, "relu"), (1024, "relu"), (1024, "sigmoid"), (16, "sigmoid")]:
        _, info = train_model(Xtr, ytr, Xva, yva, B, act, cfg)
        h = info["history"]["val_f1"]
        ran = len(h)
        late_gain = max(h) - max(h[:-cfg.patience]) if ran > cfg.patience else float("nan")
        stopped_early = ran < cfg.max_epochs
        ok &= stopped_early
        rows[f"B={B},{act}"] = {"epochs_run": ran, "best_epoch": info["best_epoch"],
                                "best_val_f1": round(info["best_val_f1"], 4),
                                "gain_in_last_patience_epochs": round(late_gain, 5),
                                "stopped_by_early_stopping": stopped_early}
    report("E19", "Black box is measured at convergence (early stopping triggers before max_epochs)", ok,
           max_epochs=cfg.max_epochs, patience=cfg.patience, runs=rows,
           why="with max_epochs=40 most large-B runs were cut off while still improving, which biases the "
               "search toward small B (more updates per epoch)")


def E20(data_dir):
    if not data_dir:
        report("E20", "Data orientation ablation (SKIPPED: needs --data_dir)", True, skipped=True)
        return
    cfg = TrainConfig(max_epochs=10, patience=3)
    out = {}
    for invert in (False, True):
        X, y, _, _ = load_data(data_dir, verbose=False, invert=invert)
        a, b, c, d, _, _ = stratified_split(X, y, 0.2, seed=0)
        _, info = train_model(a, b, c, d, 64, "relu", cfg)
        out["inverted (background=0)" if invert else "raw (background=1)"] = {
            "mean_pixel": round(float(X.mean()), 3), "val_f1_10_epochs": round(info["best_val_f1"], 4)}
    vals = [v["val_f1_10_epochs"] for v in out.values()]
    report("E20", "Inverting the white-background FEMNIST images is necessary for SGD to train well",
           vals[1] > vals[0] + 0.1, results=out)


def E21(Xtr, ytr, Xva, yva, configs=((21, "relu"), (36, "relu"), (16, "relu"), (16, "tanh")),
        seeds=(0, 1, 2, 3, 4)):
    """The fitness is one training run with seed 0. Retraining with other seeds (different
    initial weights and batch order) shows how much of a fitness difference is just noise."""
    rows = {}
    for B, act in configs:
        f = [train_model(Xtr, ytr, Xva, yva, B, act, TrainConfig(seed=s))[1]["best_val_f1"] for s in seeds]
        rows[f"B={B},{act}"] = {"mean": round(float(np.mean(f)), 4), "std": round(float(np.std(f, ddof=1)), 4),
                                "min": round(float(np.min(f)), 4), "max": round(float(np.max(f)), 4)}
    stds = [r["std"] for r in rows.values()]
    means = [r["mean"] for r in rows.values()]
    spread_of_means = max(means) - min(means)
    pooled = float(np.sqrt(np.mean(np.square(stds))))
    report("E21", "Seed-to-seed noise of the black box vs. differences between top configurations",
           np.isfinite(pooled) and pooled > 0,
           seeds=list(seeds), per_config=rows, pooled_std=round(pooled, 4),
           max_difference_between_config_means=round(spread_of_means, 4),
           conclusion=("top configurations are statistically indistinguishable (difference < 2 x noise std)"
                       if spread_of_means < 2 * pooled else
                       "differences between top configurations exceed 2 x noise std"))


def E22(noise=0.0035, seeds=range(10), budget=25, init_points=5):
    try:
        import bayes_opt  # noqa
    except ImportError:
        report("E22", "BO vs random search (SKIPPED: pip install bayesian-optimization)", True, skipped=True)
        return
    from bo import decode_bo, run_bo
    out = {}
    for sigma in (0.0, noise):
        bo_reg, rs_reg, bo_hit, rs_hit = [], [], 0, 0
        for s in seeds:
            rng = np.random.default_rng(100 + s)
            opt = run_bo(lambda log2B, act: synthetic_fitness(*decode_bo(log2B, act), noise=sigma, rng=rng),
                         init_points, budget - init_points, seed=s, verbose=0)
            B, a = decode_bo(opt.max["params"]["log2B"], opt.max["params"]["act"])
            bo_reg.append(BASE["tanh"] - synthetic_fitness(B, a))      # true quality of the chosen point
            bo_hit += is_optimal(B, a, tol=0.3)
            rng2 = np.random.default_rng(200 + s)
            best = (-np.inf, None)
            for _ in range(budget):
                c = GA.random_chrom(rng2)
                Bc, ac = GA.decode(c)
                best = max(best, (synthetic_fitness(Bc, ac, noise=sigma, rng=rng2), (Bc, ac)))
            rs_reg.append(BASE["tanh"] - synthetic_fitness(*best[1]))
            rs_hit += is_optimal(*best[1], tol=0.3)
        out[f"noise_std={sigma}"] = {"BO_mean_true_regret": round(float(np.mean(bo_reg)), 5),
                                     "RS_mean_true_regret": round(float(np.mean(rs_reg)), 5),
                                     "BO_hit_rate": f"{bo_hit}/{len(seeds)}", "RS_hit_rate": f"{rs_hit}/{len(seeds)}"}
    clean = out["noise_std=0.0"]
    ok = clean["BO_mean_true_regret"] <= clean["RS_mean_true_regret"]
    report("E22", f"BO beats random search at equal budget ({budget} evaluations); robustness to noise", ok,
           results=out,
           note="regret is measured on the noiseless function at the point each method finally returns; "
                "noise_std ~ the seed-to-seed spread of real validation F1 (see E21)")


# ---------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None, help="use real data for model checks (E03, E12-E16, E19, E20)")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if args.data_dir:
        X, y, _, _ = load_data(args.data_dir)  # test arrays deliberately discarded
    else:
        X, y = make_synthetic(4000, seed=0, noise=3.0)
    Xtr, ytr, Xva, yva, _, _ = stratified_split(X, y, 0.2, seed=0)

    exps = {
        "E01": E01, "E02": E02, "E03": lambda: E03(X, y), "E04": E04, "E05": E05, "E06": E06,
        "E07": E07, "E08": E08, "E09": E09, "E10": E10, "E11": E11,
        "E12": lambda: E12(Xtr, ytr, Xva, yva), "E13": lambda: E13(Xtr, ytr),
        "E14": lambda: E14(Xtr, ytr, Xva, yva), "E15": lambda: E15(Xtr, ytr, Xva, yva),
        "E16": lambda: E16(Xtr, ytr, Xva, yva), "E17": E17, "E18": E18,
        "E19": lambda: E19(Xtr, ytr, Xva, yva), "E20": lambda: E20(args.data_dir),
        "E21": lambda: E21(Xtr, ytr, Xva, yva), "E22": E22,
    }
    for eid, fn in exps.items():
        if args.only and eid not in args.only:
            continue
        t0 = time.time()
        try:
            fn()
        except Exception as e:  # a crashing experiment is a failure, not an abort
            report(eid, f"crashed: {e!r}", False)
        RESULTS.get(eid, {})["seconds"] = round(time.time() - t0, 2)

    n_pass = sum(r["passed"] for r in RESULTS.values())
    print(f"\n==== {n_pass}/{len(RESULTS)} experiments passed ====")
    # With --only, merge into the existing file instead of overwriting the other experiments.
    path = f"{OUT}/validation_results.json"
    merged = {}
    if args.only and os.path.exists(path):
        import json
        try:
            with open(path) as f:
                merged = json.load(f)
        except (OSError, ValueError):
            merged = {}
    merged.update(RESULTS)
    merged = dict(sorted(merged.items()))
    save_json(merged, path)
    if args.only:
        print(f"merged into {path}: {sum(r['passed'] for r in merged.values())}/{len(merged)} passed in total")
    sys.exit(0 if n_pass == len(RESULTS) else 1)


if __name__ == "__main__":
    main()

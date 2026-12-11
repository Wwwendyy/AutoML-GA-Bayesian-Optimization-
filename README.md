# Assignment 4: AutoML with a Genetic Algorithm and Bayesian Optimization

Tuning the **mini-batch size B ∈ [16, 1024]** and the **hidden activation ∈ {ReLU, sigmoid, tanh}** of a digit classifier
(digits-only Federated EMNIST, 10 classes), trained with mini-batch SGD and scored by macro-F1.

* **Part 1:** a Genetic Algorithm written from scratch (roulette rule, one-point crossover, age-based selection).
* **Part 2:** Bayesian Optimization with [`bayesian-optimization`](https://github.com/bayesian-optimization/BayesianOptimization).

| | GA | BO |
|---|---|---|
| Chosen hyper-parameters | B = 21, ReLU | B = 36, ReLU |
| Validation macro-F1 | 0.9559 | 0.9557 |
| **Test macro-F1** | **0.9672** | **0.9681** |

The full report is reproduced below, after the instructions for running the code.

## How to run

### 1. Environment

```bash
python -m venv a4env && source a4env/bin/activate     # optional, but avoids NumPy 1.x/2.x conflicts
pip install -r requirements.txt                       # numpy, scikit-learn, matplotlib, bayesian-optimization
```

### 2. Data

Download the Assignment 3 files from Canvas into `data/`: `data/train_data.npy` and `data/test_data.npy`.
They are not in the repository, because `train_data.npy` (103 MB) is over GitHub's 100 MB file limit.
`common.load_data` pools the 100 clients, keeps the digit labels 0–9 and inverts the white-background images
(see Section 0 of the report). The layout `train_X.npy, train_y.npy, test_X.npy, test_y.npy` is also supported.

### 3. Run everything

```bash
python validate.py --data_dir data   # 22 validation experiments (E01-E22), each prints evidence + PASS/FAIL
python ga.py --data_dir data         # Part 1 -> results/ga/ 
python bo.py --data_dir data         # Part 2 -> results/bo/
python compare.py                    # GA vs BO table and plots -> results/
```

Each command can be run on its own. `compare.py` needs the results of `ga.py` and `bo.py`.

| Command | What it does | Outputs |
|---|---|---|
| `validate.py` | Runs the experiments described in Sections 1.5, 2.5 and 3 of the report | `results/validation/validation_results.json`, `E05_roulette.png`, `E09_known_optimum.png` |
| `ga.py` | Runs the GA, prints every generation, retrains the best member of the last generation on train+val and evaluates it once on test | `results/ga/ga_results.json`, `ga_fitness.png`, `ga_population_map.png`, `ga_final_train_f1.png` |
| `bo.py` | Runs BO (the package's progress table goes to the console), retrains the best point and evaluates it once on test | `results/bo/bo_results.json`, `bo_progress_table.txt`, `bo_progress.png`, `bo_surrogate.png`, `bo_final_train_f1.png` |
| `compare.py` | Compares GA and BO at equal cost | `results/compare_best_so_far.png`, `results/compare_landscape.png` |

### 4. Useful options

* Run a subset of the tests: `python validate.py --data_dir data --only E09 E21`. The results are merged into the existing JSON file.
* Smoke tests without the dataset: `python ga.py --synthetic --quick`, `python bo.py --synthetic --quick`.
* GA: `--pop_size 10 --generations 10 --n_offspring 4 --pc 0.9 --pm 0.083 --scaling window` (`--scaling none` = plain roulette).
* BO: `--init_points 5 --n_iter 20`.
* Both: `--lr 0.05 --hidden 128 --max_epochs 300 --patience 10 --seed 0`.
* Rebuild the BO progress table from a saved run: `python bo.py --table_from results/bo/bo_results.json`.

### Repository layout

| File | Contents |
|---|---|
| `common.py` | Data loading (FEMNIST pooling, digit filter, inversion), stratified split, NumPy MLP with mini-batch SGD, macro-F1, cached black-box `Evaluator`, final retraining |
| `ga.py` | Part 1: encoding, roulette, one-point crossover, mutation, age-based replacement, GA plots |
| `bo.py` | Part 2: continuous relaxation and decoding, `bayes_opt` driver, progress table, BO plots |
| `compare.py` | GA vs BO comparison plots |
| `validate.py` | The 22 validation experiments |
| `REPORT.md` | The report (also below); the submitted PDF/Word report has the same content |

All runs use seed 0 and are deterministic on a given machine. Different NumPy/BLAS builds can change the last digits.

---

## Report

### 0. Setup shared by both parts

**Task.** We tune two hyper-parameters of a digit classifier on the digits-only subset of Federated EMNIST: the mini-batch size B ∈ [16, 1024] (integer) and the hidden activation ∈ {ReLU, sigmoid, tanh}. The goal is to maximize the validation macro-F1.

**Data.** As confirmed by the TA, we use the Assignment 3 files `train_data.npy` and `test_data.npy`. They contain 100 clients and 62 classes (labels 0–9 are digits, 10–61 are letters). We pool the clients and keep labels 0–9. This leaves 9,517 training images and 1,049 test images, with roughly balanced classes. The training images are split with a stratified 80/20 split (seed 0) into 7,614 training and 1,903 validation images. The test set is loaded but used only once per method, after the search has finished.

The FEMNIST images are dark ink on a white background: the mean pixel value is 0.961, so most inputs equal 1. We therefore invert them to 1 − x, so the background becomes 0. This choice is made from the training data alone and applied unchanged to the test data. Without it, the same network reaches a validation F1 of only 0.42 after 10 epochs, compared with 0.88 after inversion (test E20).

**Model and optimizer.** The network is a fully connected 784 → 128 → 10 MLP with a softmax output and cross-entropy loss, written in NumPy. It is trained with plain mini-batch SGD (learning rate 0.05, no momentum), with each epoch reshuffled. Weights use He initialization for ReLU and Glorot initialization for sigmoid and tanh. We wrote the model ourselves so that back-propagation can be checked directly (E01) and every candidate is fully deterministic given its seed (E14).

**Metric.** We implement macro-F1 ourselves: the mean over classes of 2TP / (2TP + FP + FN). It matches `sklearn.metrics.f1_score(average="macro")` to within 3.3e-16 on 300 random cases (E02).

**Black-box function.** Both methods optimize the same function, `Evaluator(B, activation)`:

- Train a model from seed 0 with the given (B, activation).
- After every epoch, evaluate the validation macro-F1.
- Stop when the validation F1 has not improved by more than 1e-4 for 10 epochs, with a cap of 300 epochs.
- Return the best validation F1 and the epoch at which it occurred.

This implements the "validation F1 at convergence" required in Part 2, and we use the same definition as the GA fitness. Identical configurations are trained once and then served from a cache. This is valid because the result is deterministic (E14).

**Final evaluation (both parts).** We retrain the chosen configuration on train + validation (9,517 images) for the number of epochs at which its validation F1 converged during the search. We record the training macro-F1 after every epoch, then evaluate once on the test set.

### 1. Part 1: Genetic Algorithm

#### 1.1 Implementation

We wrote the GA from scratch in `ga.py`, with no GA library.

- **Encoding.** A 12-bit chromosome. Bits 0–9 hold an integer v ∈ [0, 1023], mapped to B = round(2^(4 + 6v/1023)). This log scale reaches exactly 16 (v = 0) and 1024 (v = 1023) and gives 582 distinct batch sizes. Bits 10–11 encode the activation: 00 → ReLU, 01 → sigmoid, 10 → tanh.
- **Fitness.** The validation macro-F1 at convergence, as defined in Section 0.
- **Roulette rule.** Parents are drawn with probability proportional to fitness, by spinning a cumulative-sum wheel with one uniform random number. Because F1 values sit in a narrow band (0.84–0.96), raw proportions are almost uniform. We therefore apply standard windowing, f − min(f) + 0.001, before the wheel; this keeps the rule fitness-proportional. The option `--scaling none` gives plain roulette (compared in E10).
- **One-point crossover.** With probability pc = 0.9, a cut point c is drawn uniformly from 1 to 11, and the children exchange their tails after c. Otherwise the parents are copied.
- **Mutation.** Each bit is flipped independently with probability pm = 1/12.
- **Age-based selection (survivor selection).** In every generation, all members age by one, and the n_offspring = 4 oldest members are replaced by the 4 new children. Ties are broken by removing the less fit member first. Every individual therefore lives at most ceil(10 / 4) = 3 generations, whatever its fitness.
- **Settings.** Population 10, 10 generations, seed 0: 10 + 10 × 4 = 50 fitness calls, of which 36 were distinct trainings.

#### 1.2 Results

![Average and highest fitness per generation](results/ga/ga_fitness.png)
![Training F1 of the GA choice retrained on train+validation](results/ga/ga_final_train_f1.png)
*Figure 1. Left: average, highest and minimum–maximum range of the population fitness versus generation. Right: training macro-F1 versus epoch when the GA's choice (B = 21, ReLU) is retrained on train + validation; the title shows the test F1.*

The average fitness rises from 0.904 in generation 0 to 0.952 in generation 10, with one small dip at generation 8 (0.951 → 0.948), when a weak child (F1 0.911) entered the population. Over the same run the minimum rises from 0.838 to 0.944. The highest fitness increases only slightly, from 0.9547 to 0.9559, because a good configuration (B = 53, ReLU) was already present in generation 0. Selection also removed the sigmoid activation: generation 0 held 4 sigmoid, 3 ReLU and 3 tanh individuals, but from generation 3 onward the population contained only ReLU and tanh. Every member of the last generation has B ≤ 58.

| Result | Value |
|---|---|
| Highest fitness in the last generation | **B = 21, activation = ReLU**, validation macro-F1 = 0.9559 |
| Epochs for retraining (converged epoch during the search) | 70 |
| Final training macro-F1 (train + validation) | 0.9995 |
| **Test macro-F1** | **0.9672** |

#### 1.3 Non-standard plot: GA population map

![GA population map](results/ga/ga_population_map.png)
*Figure 2. Every member of every generation is drawn at (generation, B). Marker shape shows the activation, colour shows age (generations survived) and size shows fitness. Grey lines connect each newborn child to its two parents. The plot shows the population moving from large B toward B ≤ 64, sigmoid dying out, and the steady turnover caused by age-based replacement: no point is older than 2.*

#### 1.4 Edge cases (GA)

| Edge case | Handling | Evidence |
|---|---|---|
| Two activation bits encode 4 codes but only 3 activations exist (code 11) | Repair to a uniformly random valid code. Mapping 11 → ReLU would give ReLU twice the probability | E04: χ² = 1.75 against a critical value of 13.8 |
| B must stay in [16, 1024] and both ends must be reachable | Log mapping with exact endpoints, plus clipping | E04: all 4,096 chromosomes decode to [16, 1024] |
| Roulette with all-zero, all-equal or NaN fitness | Uniform fallback; NaN is treated as 0 | E05 |
| Cumulative sum rounds to 0.99999… and the random number exceeds it | The selected index is clipped to the last member | E05 |
| Crossover cut at 0 or L would just copy the parents | The cut is drawn from 1 to L − 1 | E06: all 11 cut points used |
| Ties in age when choosing who dies | Oldest first, then lower fitness | E07 |
| The best individual can die (age-based selection has no elitism) | Kept as specified. We measure it and report the best of the last generation, as the assignment asks | E11: maximum dropped in 11% of generations |
| Duplicate individuals | Served from the cache with an identical result | E14 |
| n_offspring > population size, or population < 2 | Rejected with an error | `run_ga` argument checks |

#### 1.5 Validation tests (GA)

Tests E04–E11 check the GA operators and the GA as a whole. E04–E10 run on synthetic fitness functions, so the expected answer is known exactly; E11 measures a cost of the design rather than testing a pass condition.

| ID | Question | Method | Result |
|---|---|---|---|
| E04 | Is the encoding legal and unbiased? | Decode all 4,096 chromosomes; repair code 11 30,000 times | B range [16, 1024], 582 distinct values; repair counts 9,995 / 10,096 / 9,909 |
| E05 | Does the roulette select in proportion to fitness? | 100,000 spins with fitness (0.1, 0.2, 0.3, 0.4, 0) | Maximum error 0.0025; the zero-fitness member was never chosen |
| E06 | Does crossover conserve genes? | Parents 000…0 and 111…1, 5,000 crossovers | Every locus comes from exactly one parent; cuts span 1–11; pc = 0 copies the parents |
| E07 | Is survival really age-based? | Constant fitness, so only age can matter; (N, k) = (10, 4), (10, 1), (10, 10), (7, 3) | Lifespans are bounded by ceil(N/k) = 3, 10, 1, 3 in every case |
| E08 | Are crossover and mutation the only source of new genomes? | Run with pc = pm = 0 | Unique genomes ever seen: 8, equal to the initial 8 |
| E09 | Does selection drive the GA to a known optimum? | Synthetic landscape with its optimum at B = 64, tanh; 20 seeds; compared with the same GA given constant fitness ("blind") | Final population mean 0.925 vs 0.847; optimum found 15/20 vs 4/20; random search with 50 calls also found it 15/20 |
| E10 | Is windowing needed for F1-like fitness? | Raw vs windowed roulette, 20 seeds | Gain in population mean: 0.041 (raw) vs 0.090 (windowed) |
| E11 | How often does age-based selection lose the best member? | Count generations in which the maximum drops | 22 of 200 generations (11%) |

![Roulette check](results/validation/E05_roulette.png)
![GA on the known landscape](results/validation/E09_known_optimum.png)
*Figure 3. Left (E05): fitness share against selected share over 100,000 roulette spins. Right (E09): highest fitness per generation on the synthetic landscape (mean and range over 20 seeds) with the true optimum marked.*

E09 shows that selection, not luck, moves the population toward the optimum. It also shows honestly that in a space this small (3 × 582 points) random search with the same 50 calls is just as likely to hit the optimum.

### 2. Part 2: Bayesian Optimization

#### 2.1 Implementation

We use the package linked in the assignment, `bayesian-optimization` (`bayes_opt`), in `bo.py`. The package only optimizes continuous boxes, so both hyper-parameters are relaxed to continuous variables and decoded inside the black box:

- log2B ∈ [4, 10] → B = round(2^log2B), giving 16 to 1024 on a log scale;
- act ∈ [0, 3] → activation index min(floor(act), 2), so [0, 1) is ReLU, [1, 2) is sigmoid and [2, 3] is tanh.

The black box is the converged validation macro-F1 from Section 0. We use 5 random initial points followed by 20 BO iterations (25 calls; 23 distinct trainings), with `random_state` = 0. A small GP noise term (alpha = 1e-4) is set because many continuous points decode to the same discrete configuration and return identical values.

#### 2.2 Progress output and final hyper-parameters

The package's progress output, as saved in `results/bo/bo_progress_table.txt`, is shown below. The last column marks each new best value.

| Iter | Phase | Target (val F1) | log2B | act | B | Activation | Best so far |
|---|---|---|---|---|---|---|---|
| 1 | init | 0.9095 | 7.293 | 2.146 | 157 | tanh | 0.9095 * |
| 2 | init | 0.8889 | 7.617 | 1.635 | 196 | sigmoid | 0.9095 |
| 3 | init | 0.8981 | 6.542 | 1.938 | 93 | sigmoid | 0.9095 |
| 4 | init | 0.9400 | 6.626 | 2.675 | 99 | tanh | 0.9400 * |
| 5 | init | 0.8492 | 9.782 | 1.150 | 880 | sigmoid | 0.9400 |
| 6 | BO | 0.9459 | 5.649 | 3.000 | 50 | tanh | 0.9459 * |
| 7 | BO | 0.9546 | 4.000 | 3.000 | 16 | tanh | 0.9546 * |
| 8 | BO | 0.9481 | 4.000 | 1.191 | 16 | sigmoid | 0.9546 |
| 9 | BO | 0.9553 | 4.000 | 0.000 | 16 | relu | 0.9553 * |
| 10 | BO | 0.9542 | 5.101 | 0.000 | 34 | relu | 0.9553 |
| 11 | BO | 0.8969 | 8.185 | 3.000 | 291 | tanh | 0.9553 |
| 12 | BO | 0.9504 | 4.514 | 2.241 | 23 | tanh | 0.9553 |
| 13 | BO | 0.9536 | 4.662 | 0.617 | 25 | relu | 0.9553 |
| 14 | BO | 0.9480 | 4.680 | 3.000 | 26 | tanh | 0.9553 |
| 15 | BO | 0.9537 | 4.552 | 0.000 | 23 | relu | 0.9553 |
| 16 | BO | 0.9457 | 6.299 | 0.000 | 79 | relu | 0.9553 |
| 17 | BO | 0.9546 | 4.000 | 2.286 | 16 | tanh | 0.9553 |
| 18 | BO | 0.9553 | 4.000 | 0.478 | 16 | relu | 0.9553 |
| 19 | BO | 0.9149 | 6.855 | 3.000 | 116 | tanh | 0.9553 |
| 20 | BO | 0.9253 | 7.597 | 0.000 | 194 | relu | 0.9553 |
| 21 | BO | 0.8749 | 10.000 | 3.000 | 1024 | tanh | 0.9553 |
| 22 | BO | 0.9542 | 5.529 | 0.621 | 46 | relu | 0.9553 |
| 23 | BO | 0.9255 | 5.056 | 1.435 | 33 | sigmoid | 0.9553 |
| 24 | BO | 0.9501 | 5.695 | 0.000 | 52 | relu | 0.9553 |
| 25 | BO | 0.9557 | 5.151 | 0.417 | 36 | relu | 0.9557 * |

After the 5 random points, BO moved down to B = 50 and then to the lower edge B = 16 (iterations 6–9), where it tested all three activations. It then refined within B ≤ 52, interleaved with exploratory points at B = 116, 194, 291 and 1024 (iterations 11 and 19–21), where the surrogate was most uncertain.

| Result | Value |
|---|---|
| Best point found | log2B = 5.151, act = 0.417 → **B = 36, activation = ReLU**, validation macro-F1 = 0.9557 |
| Epochs for retraining | 93 |
| Final training macro-F1 (train + validation) | 0.9988 |
| **Test macro-F1** | **0.9681** |

![BO progress](results/bo/bo_progress.png)
![Training F1 of the BO choice retrained on train+validation](results/bo/bo_final_train_f1.png)
*Figure 4. Left: validation F1 of every BO evaluation and the best value so far. Right: training macro-F1 versus epoch when BO's choice (B = 36, ReLU) is retrained on train + validation; the title shows the test F1.*

#### 2.3 Non-standard plot: BO surrogate view

![BO surrogate](results/bo/bo_surrogate.png)
*Figure 5. A Gaussian process (Matérn 2.5, the kernel family the package uses) refitted on all 25 observations. The panels show the posterior mean ± 2σ along B for each activation band. Hollow points are random initial points and filled points are BO proposals; the numbers give the evaluation order. The plot shows why BO stopped sampling sigmoid (its mean lies below the others everywhere) and where it was still uncertain (large B for ReLU and tanh).*

#### 2.4 Edge cases (BO)

| Edge case | Handling | Evidence |
|---|---|---|
| Upper bound act = 3.0 is inclusive in the package and would index a 4th activation | Clip the index to 2 (tanh) | E17 |
| log2B exactly 4 or 10, or slightly outside after floating-point error | Round, then clip to [16, 1024] | E17 |
| Many continuous points decode to the same discrete configuration | Cache: no retraining and an identical value; GP noise term alpha = 1e-4 keeps the kernel matrix well conditioned | E14; 25 calls → 23 trainings |
| A categorical variable on a continuous axis | Equal-width bands [0,1), [1,2), [2,3] give each activation the same prior volume | E17 |
| The black box must be measured at convergence, not after a fixed budget | Early stopping with patience 10 and a cap of 300; a warning is printed if the cap is reached | E19; no BO configuration reached the cap |
| A noisy black box: a different seed gives a different F1 | Measured in E21 and simulated in E22; seed 0 is fixed so each value is reproducible | E21, E22 |

#### 2.5 Validation tests (BO)

| ID | Question | Method | Result |
|---|---|---|---|
| E17 | Is the continuous-to-discrete decoding correct at every boundary? | 7 boundary points, including (6.0, 0.999), (6.0, 1.0) and (10.2, 3.5) | All decoded as expected |
| E18 | Does our BO set-up find a known optimum? | Synthetic landscape with its optimum at B = 64, tanh; 25 evaluations; 10 seeds | Found it 10 times out of 10; mean regret 0.0002 |
| E22 | Is BO better than random search at equal cost, and is it robust to noise? | 25 evaluations, 10 seeds, without noise and with noise σ = 0.0035 (the real level from E21) | Without noise: regret 0.0002 vs 0.0019, optimum found 10/10 vs 6/10. With noise: regret 0.0042 vs 0.0029, 6/10 vs 6/10 |

E22 is the most informative BO test. Without noise, BO is about 9 times better than random search. With noise of the size we actually measured, BO's advantage disappears, because the package returns the highest observed value, and that value is biased upward by noise. This motivates one of the follow-up experiments in Section 5.

### 3. Tests of the shared pipeline (data, model, black box)

These tests underpin both parts: if any of them failed, neither search would be meaningful.

| ID | Question | Method | Result |
|---|---|---|---|
| E01 | Is back-propagation correct? | Central finite differences in float64 for every parameter | Maximum relative error 2.2e-9 (threshold 1e-6) for all three activations |
| E02 | Is macro-F1 correct? | Compare with sklearn on 300 random cases; degenerate inputs | Maximum difference 3.3e-16; constant prediction gives 0.0182 as computed by hand |
| E03 | Is the split leak-free and stratified? | Index overlap, fractions and class shares; a class with only 1–2 samples | Disjoint; 20.0% validation; maximum class-share deviation 0.0002 |
| E12 | Is there leakage or a metric bug? | Train on shuffled labels | Validation F1 0.079 (chance ≈ 0.10) vs 0.884 with real labels |
| E13 | Can the model learn at all? | Memorise 200 samples | Training F1 = 1.000 |
| E14 | Is the black box deterministic, and is the cache correct? | Same configuration twice, then a fresh evaluator | Identical F1 (0.79416), trained once |
| E15 | Does B behave as theory predicts? | One epoch at a fixed learning rate | Updates per epoch 476 / 119 / 30 / 8 give validation F1 0.83 / 0.71 / 0.32 / 0.09 for B = 16 / 64 / 256 / 1024 |
| E16 | Is training robust to extreme settings? | Learning rate 10^4; B = 1024 on 100 samples; B = 15 and B = 1025 | No crash and a finite F1; one full batch per epoch; out-of-range values rejected |
| E19 | Is the fitness measured at convergence? | Extreme configurations under the default settings | All stop by early stopping (52–291 epochs, below the 300 cap) |
| E20 | Is inverting the images justified? | Raw vs inverted images, same model | Validation F1 0.415 vs 0.884 after 10 epochs |
| E21 | How noisy is the black box? | Retrain 4 top configurations with 5 seeds each | Pooled standard deviation 0.0038; largest difference between means 0.0053 |

E19 also records a correction we made. Our first cap of 40 epochs stopped 27 of 30 GA evaluations while they were still improving. Since a small B performs more updates per epoch, that cap biased the search toward small B. Raising the cap to 300 with a patience of 10 removed the bias. Across all 59 trainings in the final runs, only one configuration (B = 614, sigmoid, a poor configuration) reached the cap.

![Combined landscape](results/compare_landscape.png)
*Figure 6 (non-standard). Every configuration trained by either method, coloured by validation F1. Circles were trained only by the GA, squares only by BO, and stars by both.*

### 4. Comparison of GA and BO

| | GA | BO |
|---|---|---|
| Chosen hyper-parameters | B = 21, ReLU | B = 36, ReLU |
| Validation macro-F1 | 0.9559 | 0.9557 |
| Test macro-F1 | 0.9672 | 0.9681 |
| Fitness calls / distinct trainings | 50 / 36 | 25 / 23 |

**Chosen hyper-parameters.** Both methods chose ReLU and a small batch size, and both landscapes agree: F1 falls as B grows, and sigmoid is the weakest activation at every B (Figures 5 and 6). The two choices are statistically tied. Retrained with 5 seeds, B = 21 gives 0.9534 ± 0.0036 and B = 36 gives 0.9505 ± 0.0043, and every gap between the top configurations is below twice the noise standard deviation (E21). Interestingly, the best mean over seeds belongs to B = 16 with ReLU (0.9558), which neither method returned. Both methods choose using a single noisy evaluation. The test-set difference of 0.0009 corresponds to about one of 1,049 images.

![Equal-cost comparison](results/compare_best_so_far.png)
*Figure 7. Best validation F1 so far versus the number of distinct trainings. Both methods reach about 0.955 within 9 trainings; BO used 23 trainings in total and the GA 36.*

**Pros and cons.**

- **Genetic algorithm.**
  - Pros: it needs no model of the objective and handles discrete or categorical genes natively through the binary encoding. A whole generation can be evaluated in parallel, and the population keeps several good regions alive; the last generation contained both ReLU and tanh.
  - Cons: it is less sample-efficient. It also has many settings of its own (population size, pc, pm, scaling, offspring per generation), and age-based survival without elitism can discard the best individual (11% of generations in E11). The binary encoding adds artifacts: 1,024 codes map to only 582 distinct B values, and code 11 needs repair.
- **Bayesian optimization.**
  - Pros: it is sample-efficient (10/10 hits with 25 calls in E18, and 23 trainings here). The surrogate is interpretable and provides uncertainty, which directs exploration (Figure 5).
  - Cons: the activation has to be relaxed onto a continuous axis, which imposes an artificial order ReLU < sigmoid < tanh with assumed smoothness between them. Standard BO is sequential and hard to parallelize. Its final answer is the highest noisy observation, so it is sensitive to noise in the black box (E22: regret 0.0042 vs 0.0029 for random search).

### 5. With three more months: further validation and experiments

1. **Noise-aware selection.** Re-evaluate the top 5 configurations of each method with 10 or more seeds before choosing. Select BO's result by the GP posterior mean instead of the best observation, and repeat E22 to check that this removes the noise penalty.
2. **Many independent runs.** Run each method 30 times with different seeds and record the distribution of test F1 and the cost to reach 0.95. Compare the distributions with a Wilcoxon test against random search, successive halving and Hyperband at equal wall-clock time.
3. **Separate batch size from learning rate.** Tune the learning rate jointly with B, or use the linear scaling rule (learning rate ∝ B). This would show whether "small B is better" is a property of the data or of the fixed learning rate.
4. **Better BO for the categorical variable.** Use one-hot encoding, a separate GP per activation, or a mixed-variable kernel. Measure surrogate quality with leave-one-out predictive log-likelihood on the evaluated points.
5. **GA ablations.** Pure age-based selection vs elitism, Gray-code vs binary encoding, several mutation rates and population sizes, and raw vs windowed roulette on the real objective, each over many seeds.
6. **Federated structure.** Split validation by client instead of by sample, so validation measures generalisation to unseen writers, and check whether the chosen hyper-parameters change.
7. **Sensitivity of "convergence".** Vary the patience (5–30) and min-delta, and test whether the ranking of configurations stays stable (Spearman correlation).
8. **Architecture.** Repeat the study with a small CNN to see whether the preference for ReLU and small B carries over.

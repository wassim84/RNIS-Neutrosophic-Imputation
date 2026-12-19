"""
ga_feature_selection.py
=======================
Feature selection by Genetic Algorithm (wrapper method).

Features:
  - Binary chromosome (1 gene = 1 feature), free length
  - Fast proxy fitness (Ridge + 1 train/val split) during the generations
  - Separate final validation (RandomForest + KFold-5) on the best chromosome
  - Elitism (top-2 kept), tournament selection (k=3)
  - Uniform crossover (Pc=0.7), flip-bit mutation (Pm=0.02/gene)
  - joblib parallelisation + numpy.tobytes() cache
  - Maximal numpy vectorisation
"""

import time
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error


# ─────────────────────────────────────────────
#  1.  PROXY FITNESS (fast — single split)
# ─────────────────────────────────────────────

def _proxy_fitness(chromosome, X, y, alpha_penalty, random_state):
    """
    Evaluate a chromosome with Ridge + a single train/val split.
    Returns  RMSE_val * (1 + alpha * proportion_features)
    """
    selected = np.where(chromosome == 1)[0]
    if len(selected) == 0:
        return float("inf")

    proportion = len(selected) / len(chromosome)
    X_sel = X[:, selected]

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_sel, y, test_size=0.25, random_state=random_state
    )

    try:
        model = Ridge(alpha=1.0, random_state=random_state)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        return rmse * (1.0 + alpha_penalty * proportion)
    except Exception:
        return float("inf")


# ─────────────────────────────────────────────
#  2.  POPULATION EVALUATION (parallel + cache)
# ─────────────────────────────────────────────

def _evaluate_population(population, X, y, alpha_penalty, random_state, cache):
    """
    Evaluate all chromosomes in parallel with a cache.
    """
    fitnesses = np.full(len(population), np.inf)
    to_compute = []      # indices not in the cache

    for i, ind in enumerate(population):
        key = ind.tobytes()
        if key in cache:
            fitnesses[i] = cache[key]
        else:
            to_compute.append(i)

    if to_compute:
        results = Parallel(n_jobs=-1, prefer="threads")(
            delayed(_proxy_fitness)(
                population[i], X, y, alpha_penalty, random_state
            )
            for i in to_compute
        )
        for i, fit in zip(to_compute, results):
            fitnesses[i] = fit
            cache[population[i].tobytes()] = fit

    return fitnesses


# ─────────────────────────────────────────────
#  3.  GENETIC OPERATORS
# ─────────────────────────────────────────────

def _tournament_selection(population, fitnesses, k=3, rng=None):
    """Tournament selection (k individuals drawn, the best wins)."""
    idx = rng.choice(len(population), size=k, replace=False)
    best = idx[np.argmin(fitnesses[idx])]
    return population[best].copy()


def _uniform_crossover(p1, p2, cx_pb, rng):
    """Uniform crossover: each gene taken at random from p1 or p2."""
    if rng.random() < cx_pb:
        mask = rng.integers(0, 2, size=len(p1)).astype(bool)
        child = np.where(mask, p1, p2)
    else:
        child = p1.copy()
    return child


def _flip_mutation(individual, mut_pb, mandatory_idx, rng):
    """Vectorised flip-bit mutation (Pm per gene)."""
    flip_mask = rng.random(size=len(individual)) < mut_pb
    individual = individual ^ flip_mask.astype(int)
    if mandatory_idx is not None:
        individual[mandatory_idx] = 1
    if individual.sum() == 0:
        individual[rng.integers(len(individual))] = 1
    return individual


# ─────────────────────────────────────────────
#  4.  MAIN ALGORITHM
# ─────────────────────────────────────────────

def run_ga_feature_selection(
    X,
    y,
    population_size=50,
    generations=40,
    cx_pb=0.7,
    mut_pb=0.02,
    alpha_penalty=0.01,
    elite_size=2,
    tournament_k=3,
    mandatory_idx=None,
    random_state=42,
    verbose=True,
):
    """
    Feature selection by GA.

    Parameters
    ----------
    X               : np.ndarray  shape (n_samples, n_features)
    y               : np.ndarray  shape (n_samples,)
    mandatory_idx   : int or None — index of the feature that is ALWAYS selected
    alpha_penalty   : float       — parsimony penalty

    Returns
    --------
    best_chromosome : np.ndarray  binary, length n_features
    history         : list[dict]  {'gen', 'best_fitness', 'n_features', 'time_s'}
    """
    rng = np.random.default_rng(random_state)
    n_features = X.shape[1]
    cache = {}
    history = []

    # ── Free initialisation (each gene independent ~ Bernoulli(0.5)) ──
    population = [
        rng.integers(0, 2, size=n_features) for _ in range(population_size)
    ]
    # Force the mandatory feature + avoid empty chromosomes
    for ind in population:
        if mandatory_idx is not None:
            ind[mandatory_idx] = 1
        if ind.sum() == 0:
            ind[rng.integers(n_features)] = 1

    if verbose:
        print(f"  [GA-FS] Init: pop={population_size}, gen={generations}, "
              f"Pc={cx_pb}, Pm={mut_pb}, alpha={alpha_penalty}, "
              f"n_features={n_features}")

    fitnesses = _evaluate_population(
        population, X, y, alpha_penalty, random_state, cache
    )

    for gen in range(generations):
        t0 = time.time()

        # ── Elitism: the top-2 survive unchanged ──
        elite_idx = np.argsort(fitnesses)[:elite_size]
        new_pop = [population[i].copy() for i in elite_idx]

        # ── Fill the rest ──
        while len(new_pop) < population_size:
            p1 = _tournament_selection(population, fitnesses, tournament_k, rng)
            p2 = _tournament_selection(population, fitnesses, tournament_k, rng)
            child = _uniform_crossover(p1, p2, cx_pb, rng)
            child = _flip_mutation(child, mut_pb, mandatory_idx, rng)
            new_pop.append(child)

        population = new_pop
        fitnesses = _evaluate_population(
            population, X, y, alpha_penalty, random_state, cache
        )

        best_i = int(np.argmin(fitnesses))
        best_fit = float(fitnesses[best_i])
        n_sel = int(population[best_i].sum())
        elapsed = time.time() - t0
        history.append({
            "gen": gen + 1,
            "best_fitness": best_fit,
            "n_features": n_sel,
            "time_s": elapsed
        })

        if verbose and ((gen + 1) % 5 == 0 or gen == 0):
            print(f"  [GA-FS] Gen {gen+1:3d}/{generations} | "
                  f"Penalized RMSE: {best_fit:.4f} | "
                  f"Features: {n_sel}/{n_features} | "
                  f"Cache hits: {len(cache)} | "
                  f"Time: {elapsed:.2f}s")

    best_idx = int(np.argmin(fitnesses))
    best_chromosome = population[best_idx].copy()

    return best_chromosome, history


# ─────────────────────────────────────────────
#  5.  FINAL VALIDATION (RandomForest + KFold-5)
# ─────────────────────────────────────────────

def final_validation(best_chromosome, X, y, random_state=42, cv=5):
    """
    Re-evaluate the best chromosome with RandomForest + KFold-5.
    Called only ONCE, after the GA has converged.

    Returns
    --------
    selected_indices : np.ndarray — indices of the selected features
    rmse_cv          : float      — mean RMSE (cross-validation)
    r2_cv            : float      — mean R² (cross-validation)
    """
    selected = np.where(best_chromosome == 1)[0]
    X_sel = X[:, selected]

    model = RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1)
    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)

    rmse_scores = np.sqrt(-cross_val_score(
        model, X_sel, y, cv=kf, scoring="neg_mean_squared_error", n_jobs=-1
    ))
    r2_scores = cross_val_score(
        model, X_sel, y, cv=kf, scoring="r2", n_jobs=-1
    )

    return selected, float(rmse_scores.mean()), float(r2_scores.mean())


# ─────────────────────────────────────────────
#  6.  HIGH-LEVEL INTERFACE (pipeline integration)
# ─────────────────────────────────────────────

def ga_select(
    X,
    y,
    mandatory_feature_idx=None,
    population_size=50,
    generations=40,
    cx_pb=0.7,
    mut_pb=0.02,
    alpha_penalty=0.01,
    random_state=42,
    verbose=True,
):
    """
    Main interface for use in a pipeline.

    Returns
    --------
    X_reduced        : np.ndarray — X reduced to the selected features
    selected_indices : np.ndarray — indices of the selected features
    history          : list[dict] — convergence history
    val_rmse         : float      — final RMSE (RF+KFold-5)
    val_r2           : float      — final R²   (RF+KFold-5)
    """
    best_chromosome, history = run_ga_feature_selection(
        X, y,
        population_size=population_size,
        generations=generations,
        cx_pb=cx_pb,
        mut_pb=mut_pb,
        alpha_penalty=alpha_penalty,
        mandatory_idx=mandatory_feature_idx,
        random_state=random_state,
        verbose=verbose,
    )

    selected_indices, val_rmse, val_r2 = final_validation(
        best_chromosome, X, y, random_state=random_state
    )

    X_reduced = X[:, selected_indices]

    if verbose:
        print(f"\n  [GA-FS] === Final result ===")
        print(f"  Selected features: {len(selected_indices)} / {X.shape[1]}")
        print(f"  Indices                : {selected_indices.tolist()}")
        print(f"  RMSE (RF+KFold-5)      : {val_rmse:.4f}")
        print(f"  R²   (RF+KFold-5)      : {val_r2:.4f}")

    return X_reduced, selected_indices, history, val_rmse, val_r2


# ─────────────────────────────────────────────
#  7.  STANDALONE TEST (make_regression)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.datasets import make_regression

    print("=" * 60)
    print("  TEST GA Feature Selection — make_regression")
    print("=" * 60)

    X_test, y_test, true_features = make_regression(
        n_samples=500, n_features=40, n_informative=10,
        noise=30, random_state=42, coef=True
    )
    true_idx = np.argsort(np.abs(true_features))[-10:]
    print(f"\n  Truly informative features (sklearn): {sorted(true_idx.tolist())}")

    X_reduced, selected, history, rmse, r2 = ga_select(
        X_test, y_test,
        population_size=50,
        generations=40,
        alpha_penalty=0.01,
        random_state=42,
        verbose=True,
    )

    print(f"\n  Features selected by the GA             : {sorted(selected.tolist())}")
    overlap = len(set(selected.tolist()) & set(true_idx.tolist()))
    print(f"  Overlap with the true features          : {overlap}/10")

    # Convergence curve
    gens  = [h["gen"] for h in history]
    fits  = [h["best_fitness"] for h in history]
    nfeat = [h["n_features"] for h in history]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax1.plot(gens, fits, "b-o", ms=3)
    ax1.set_ylabel("Penalized RMSE (proxy)")
    ax1.set_title("GA Convergence — Feature Selection")
    ax1.grid(True, alpha=0.3)

    ax2.plot(gens, nfeat, "g-o", ms=3)
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Number of Selected Features")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    from rnis.paths import PLOTS_DIR
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_png = PLOTS_DIR / "ga_fs_convergence_test.png"
    plt.savefig(out_png, dpi=120)
    print(f"\n  Convergence curve saved: {out_png}")
    print("=" * 60)

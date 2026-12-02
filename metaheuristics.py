"""
Metaheuristic optimization algorithms in Python.

Includes:
    1. Ant Colony Optimization (ACO)
    2. Cuckoo Search (CS)
    3. Grey Wolf Optimization (GWO)

Each algorithm is a self-contained minimizer. To use any of them for your
own application:

    1. Write your objective function:  def my_objective(x): return <float>
    2. Set bounds = [(min, max), ...]  one per decision variable.
    3. Call: best_x, best_fit = algorithm(my_objective, bounds, ...)

Only tweak the hyper-parameters (population size, iterations, etc.) — the
internals stay the same.
"""

import random
import math


# ======================================================================
# 1. ANT COLONY OPTIMIZATION
# ======================================================================
def ant_colony_optimization(objective, bounds, n_ants=20, n_iterations=100,
                            n_bins=10, evaporation=0.1, alpha=1.0, beta=2.0,
                            Q=100.0, seed=None):
    """
    Minimize `objective(x)` using Ant Colony Optimization.

    Parameters
    ----------
    objective : callable
        f(x) -> float. Lower is better. x is a list of floats.
    bounds : list of (float, float)
        [(min_dim0, max_dim0), ...] one per variable.
    n_ants : int
        Number of ants per iteration.
    n_iterations : int
        Number of iterations.
    n_bins : int
        Discrete bins per dimension.
    evaporation : float
        Pheromone evaporation rate (0 = keep all, 1 = forget all).
    alpha : float
        Importance of pheromone when choosing a bin.
    beta : float
        Importance of heuristic when choosing a bin.
    Q : float
        Pheromone deposit constant.
    seed : int or None
        Random seed.

    Returns
    -------
    best_x : list of float
    best_fit : float
    """
    if seed is not None:
        random.seed(seed)

    dim = len(bounds)

    # Bin edges per dimension (shared by all ants).
    bin_edges = []
    for (lo, hi) in bounds:
        step = (hi - lo) / n_bins
        edges = [lo + i * step for i in range(n_bins + 1)]
        bin_edges.append(edges)

    # Pheromone trails: [dimension][bin] -> float.
    pheromone = [[1.0 for _ in range(n_bins)] for _ in range(dim)]

    best_x = None
    best_fit = float('inf')

    for _ in range(n_iterations):
        iteration_solutions = []

        # Each ant builds one solution.
        for _ in range(n_ants):
            x = []
            chosen_bins = []

            for d in range(dim):
                weights = []
                for b in range(n_bins):
                    tau = pheromone[d][b] ** alpha
                    heuristic = 1.0   # uniform; replace with domain knowledge if desired
                    weights.append(tau * (heuristic ** beta))

                total = sum(weights)
                if total == 0:
                    probs = [1.0 / n_bins] * n_bins
                else:
                    probs = [w / total for w in weights]

                # Roulette-wheel selection.
                r = random.random()
                cum = 0.0
                picked = n_bins - 1
                for b in range(n_bins):
                    cum += probs[b]
                    if r <= cum:
                        picked = b
                        break

                chosen_bins.append(picked)

                lo = bin_edges[d][picked]
                hi = bin_edges[d][picked + 1]
                x.append(random.uniform(lo, hi))

            fit = objective(x)
            iteration_solutions.append((x, fit, chosen_bins))

            if fit < best_fit:
                best_fit = fit
                best_x = list(x)

        # Evaporate pheromone.
        for d in range(dim):
            for b in range(n_bins):
                pheromone[d][b] *= (1.0 - evaporation)

        # Deposit pheromone on bins used by ants.
        for (x, fit, chosen_bins) in iteration_solutions:
            deposit = Q / (fit + 1e-12)
            for d in range(dim):
                b = chosen_bins[d]
                pheromone[d][b] += deposit

    return best_x, best_fit


# ======================================================================
# 2. CUCKOO SEARCH
# ======================================================================
def _levy_flight(dim, beta=1.5):
    """Generate a Levy-flight step vector of length `dim` (Mantegna's algorithm)."""
    sigma_u = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
               (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)

    step = []
    for _ in range(dim):
        u = random.gauss(0, sigma_u)
        v = random.gauss(0, 1)
        step.append(u / (abs(v) ** (1 / beta)))
    return step


def cuckoo_search(objective, bounds, n_nests=25, n_iterations=100,
                  pa=0.25, alpha=0.01, beta=1.5, seed=None):
    """
    Minimize `objective(x)` using Cuckoo Search.

    Parameters
    ----------
    objective : callable
        f(x) -> float. Lower is better. x is a list of floats.
    bounds : list of (float, float)
        [(min_dim0, max_dim0), ...]
    n_nests : int
        Number of nests (population size).
    n_iterations : int
        Number of generations.
    pa : float
        Probability of abandoning a worst nest (0 to 1).
    alpha : float
        Step-size scaling factor for the Levy flight.
    beta : float
        Levy distribution exponent (usually 1.5).
    seed : int or None
        Random seed.

    Returns
    -------
    best_x : list of float
    best_fit : float
    """
    if seed is not None:
        random.seed(seed)

    dim = len(bounds)

    # Initialize nests randomly inside bounds.
    nests = []
    for _ in range(n_nests):
        nest = [random.uniform(lo, hi) for (lo, hi) in bounds]
        nests.append(nest)

    fitness = [objective(nest) for nest in nests]

    best_idx = min(range(n_nests), key=lambda i: fitness[i])
    best_x = list(nests[best_idx])
    best_fit = fitness[best_idx]

    for _ in range(n_iterations):
        # Each cuckoo lays an egg via Levy flight from a random nest.
        for i in range(n_nests):
            step = _levy_flight(dim, beta)
            new_nest = []
            for d in range(dim):
                val = nests[i][d] + alpha * step[d] * (
                    nests[i][d] - nests[random.randrange(n_nests)][d]
                )
                lo, hi = bounds[d]
                val = max(lo, min(hi, val))
                new_nest.append(val)

            new_fit = objective(new_nest)

            # Greedy replacement.
            if new_fit < fitness[i]:
                nests[i] = new_nest
                fitness[i] = new_fit

        # Abandon a fraction pa of the worst nests.
        n_abandon = max(1, int(pa * n_nests))
        order = sorted(range(n_nests), key=lambda i: fitness[i], reverse=True)
        for idx in order[:n_abandon]:
            nests[idx] = [random.uniform(lo, hi) for (lo, hi) in bounds]
            fitness[idx] = objective(nests[idx])

        # Update global best.
        for i in range(n_nests):
            if fitness[i] < best_fit:
                best_fit = fitness[i]
                best_x = list(nests[i])

    return best_x, best_fit


# ======================================================================
# 3. GREY WOLF OPTIMIZATION
# ======================================================================
def grey_wolf_optimization(objective, bounds, n_wolves=20, n_iterations=100,
                           seed=None):
    """
    Minimize `objective(x)` using Grey Wolf Optimization.

    Parameters
    ----------
    objective : callable
        f(x) -> float. Lower is better. x is a list of floats.
    bounds : list of (float, float)
        [(min_dim0, max_dim0), ...]
    n_wolves : int
        Population size (must be >= 3).
    n_iterations : int
        Number of iterations.
    seed : int or None
        Random seed.

    Returns
    -------
    best_x : list of float
    best_fit : float
    """
    if seed is not None:
        random.seed(seed)

    dim = len(bounds)
    n_wolves = max(n_wolves, 3)

    # Initialize wolves randomly inside bounds.
    wolves = []
    for _ in range(n_wolves):
        wolf = [random.uniform(lo, hi) for (lo, hi) in bounds]
        wolves.append(wolf)

    fitness = [objective(wolf) for wolf in wolves]

    def sort_wolves():
        order = sorted(range(n_wolves), key=lambda i: fitness[i])
        return order[0], order[1], order[2]

    alpha_idx, beta_idx, delta_idx = sort_wolves()
    alpha_x = list(wolves[alpha_idx])
    beta_x = list(wolves[beta_idx])
    delta_x = list(wolves[delta_idx])
    alpha_fit = fitness[alpha_idx]
    beta_fit = fitness[beta_idx]
    delta_fit = fitness[delta_idx]

    for t in range(n_iterations):
        # Linearly decreased coefficient a: 2 -> 0.
        a = 2 * (1 - t / n_iterations)

        # Re-sort leaders each iteration.
        alpha_idx, beta_idx, delta_idx = sort_wolves()
        alpha_x = list(wolves[alpha_idx])
        beta_x = list(wolves[beta_idx])
        delta_x = list(wolves[delta_idx])
        alpha_fit = fitness[alpha_idx]
        beta_fit = fitness[beta_idx]
        delta_fit = fitness[delta_idx]

        # Update every wolf.
        for i in range(n_wolves):
            new_wolf = []
            for d in range(dim):
                lo, hi = bounds[d]

                r1 = random.random(); r2 = random.random()
                A1 = 2 * a * r1 - a; C1 = 2 * r2
                D_alpha = abs(C1 * alpha_x[d] - wolves[i][d])
                X1 = alpha_x[d] - A1 * D_alpha

                r1 = random.random(); r2 = random.random()
                A2 = 2 * a * r1 - a; C2 = 2 * r2
                D_beta = abs(C2 * beta_x[d] - wolves[i][d])
                X2 = beta_x[d] - A2 * D_beta

                r1 = random.random(); r2 = random.random()
                A3 = 2 * a * r1 - a; C3 = 2 * r2
                D_delta = abs(C3 * delta_x[d] - wolves[i][d])
                X3 = delta_x[d] - A3 * D_delta

                val = (X1 + X2 + X3) / 3.0
                val = max(lo, min(hi, val))
                new_wolf.append(val)

            wolves[i] = new_wolf
            fitness[i] = objective(wolves[i])

    best_idx = min(range(n_wolves), key=lambda i: fitness[i])
    best_x = list(wolves[best_idx])
    best_fit = fitness[best_idx]

    return best_x, best_fit


# ======================================================================
# Example usage (run with: python metaheuristics.py)
# ======================================================================
if __name__ == "__main__":
    def sphere(x):
        return sum(v ** 2 for v in x)

    bounds = [(-5, 5), (-5, 5)]

    print("Ant Colony Optimization:")
    bx, bf = ant_colony_optimization(sphere, bounds, n_ants=30,
                                     n_iterations=50, n_bins=20, seed=42)
    print("  Best x :", bx)
    print("  Best f :", bf)

    print("\nCuckoo Search:")
    bx, bf = cuckoo_search(sphere, bounds, n_nests=30,
                           n_iterations=60, pa=0.25, alpha=0.01, seed=42)
    print("  Best x :", bx)
    print("  Best f :", bf)

    print("\nGrey Wolf Optimization:")
    bx, bf = grey_wolf_optimization(sphere, bounds, n_wolves=25,
                                    n_iterations=60, seed=42)
    print("  Best x :", bx)
    print("  Best f :", bf)

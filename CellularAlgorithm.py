from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score


class EvolvingFastAndSlowFeatureSelector:
    """Implementation of 'Feature Selection with Evolving, Fast and Slow'

    (Uzay Cetin & Yunus Emre Gundogmus, 2020).
    """

    def __init__(
        self,
        pop_size=20,
        mu_slow=0.10,
        mu_fast=1.0,
        alpha=0.90,
        g_in=5,
        outer_cycles=4,
        estimator=None,
        cv=3,
        seed=42,
    ):
        self.N = pop_size
        self.mu_slow = mu_slow
        self.mu_fast = mu_fast
        self.alpha = alpha
        self.g_in = (
            g_in  # Inner generations before merging Fast & Slow populations
        )
        self.outer_cycles = outer_cycles
        self.estimator = (
            estimator
            if estimator is not None
            else LogisticRegression(max_iter=500)
        )
        self.cv = cv
        self.rng = np.random.default_rng(seed)

    def _fitness(self, chromosome, X, y):
        """Equation (1) from the paper:

        fitness(x) = alpha * score(x) + (1 - alpha) * (1 - N_x / N_all)
        """
        n_all = len(chromosome)
        n_x = int(np.sum(chromosome))

        # Prevent empty feature subset
        if n_x == 0:
            return 0.0, 0.0

        selected_cols = np.where(chromosome == 1)[0]
        X_sub = X[:, selected_cols]

        # Cross-validation accuracy score(x)
        cv_score = np.mean(
            cross_val_score(self.estimator, X_sub, y, cv=self.cv, scoring="accuracy")
        )

        feature_reduction_term = 1.0 - (n_x / n_all)
        fit = (self.alpha * cv_score) + (
            (1.0 - self.alpha) * feature_reduction_term
        )
        return fit, cv_score

    def _evaluate_population(self, population, X, y):
        results = [self._fitness(chrom, X, y) for chrom in population]
        fitness_scores = np.array([r[0] for r in results])
        cv_scores = np.array([r[1] for r in results])
        return fitness_scores, cv_scores

    def _select_parents(self, population, fitness_scores, rng):
        """Fitness-proportionate selection: higher fitness -> higher chance of selection."""
        total_fit = np.sum(fitness_scores)
        if total_fit <= 0:
            probs = np.ones(len(population)) / len(population)
        else:
            probs = fitness_scores / total_fit

        # Select N - 1 pairs of parents
        parent_indices = rng.choice(
            len(population), size=(self.N - 1, 2), replace=True, p=probs
        )
        return parent_indices

    def _recombine_and_mutate(self, population, parent_indices, mu, rng):
        """Section II-C & Fig. 3:

        1. Single-point cutoff recombination of parent pairs.
        2. Bit-flip mutation with probability mu.
        """
        n_features = population.shape[1]
        offspring = np.zeros((self.N - 1, n_features), dtype=np.int8)

        for idx, (p1_idx, p2_idx) in enumerate(parent_indices):
            parent1 = population[p1_idx]
            parent2 = population[p2_idx]

            # Random cutoff point for single-point crossover (Fig. 3)
            cutoff = rng.integers(1, n_features)
            child = np.concatenate([parent1[:cutoff], parent2[cutoff:]])

            # Bit-flip mutation with probability mu
            # Note: In the paper's implementation, mu controls gene flip probability
            # (for mu=1.0, each gene has a flip mask; here we scale/apply per-gene flip probability)
            flip_prob = min(
                mu, 0.5
            ) if mu == 1.0 else mu  # Standard bit-flip interpretation; see note below
            mutation_mask = rng.random(n_features) < mu
            # If mu == 1.0, flipping every single bit inverts the chromosome completely (long jump)
            child = np.bitwise_xor(child, mutation_mask.astype(np.int8))

            # Ensure at least one feature remains selected
            if np.sum(child) == 0:
                child[rng.integers(0, n_features)] = 1

            offspring[idx] = child

        return offspring

    def _run_standard_ga(self, init_pop, X, y, mu, seed):
        """Standard Genetic Algorithm building block (Section II & Fig. 1).

        Runs independently for G_in generations.
        """
        rng = np.random.default_rng(seed)
        population = init_pop.copy()

        for _ in range(self.g_in):
            # 1. Evaluation step
            fitness_scores, _ = self._evaluate_population(population, X, y)

            # Identify the single best agent ("1, Keep the best agent")
            best_idx = np.argmax(fitness_scores)
            best_agent = population[best_idx].copy()

            # 2. Select N - 1 parent pairs
            parent_indices = self._select_parents(
                population, fitness_scores, rng
            )

            # 3. Reproduction & Mutation -> N - 1 offspring
            offspring = self._recombine_and_mutate(
                population, parent_indices, mu, rng
            )

            # 4. Merge N - 1 offspring + 1 best agent -> New Population of size N
            population = np.vstack([best_agent[None, :], offspring])

        return population

    def fit(self, X, y):
        n_features = X.shape[1]

        # Random creation of initial population of size N (Fig. 1 & Fig. 4)
        population = self.rng.integers(0, 2, size=(self.N, n_features), dtype=np.int8)
        for i in range(self.N):
            if np.sum(population[i]) == 0:
                population[i, self.rng.integers(0, n_features)] = 1

        best_overall_chrom = None
        best_overall_fitness = -1.0
        best_overall_acc = 0.0

        for cycle in range(self.outer_cycles):
            seed_fast = int(self.rng.integers(0, 1_000_000))
            seed_slow = int(self.rng.integers(0, 1_000_000))

            # Run Evolving Fast (high mu) and Evolving Slow (low mu) in parallel (Fig. 4)
            with ThreadPoolExecutor(max_workers=2) as executor:
                future_fast = executor.submit(
                    self._run_standard_ga,
                    population,
                    X,
                    y,
                    self.mu_fast,
                    seed_fast,
                )
                future_slow = executor.submit(
                    self._run_standard_ga,
                    population,
                    X,
                    y,
                    self.mu_slow,
                    seed_slow,
                )
                pop_fast = future_fast.result()
                pop_slow = future_slow.result()

            # Merge into population of size 2N (Fig. 4)
            merged_pop = np.vstack([pop_fast, pop_slow])

            # Evaluate all 2N chromosomes and select top N most successful
            merged_fitness, merged_acc = self._evaluate_population(
                merged_pop, X, y
            )
            top_n_indices = np.argsort(merged_fitness)[::-1][: self.N]

            population = merged_pop[top_n_indices]

            # Track best solution
            if merged_fitness[top_n_indices[0]] > best_overall_fitness:
                best_overall_fitness = merged_fitness[top_n_indices[0]]
                best_overall_acc = merged_acc[top_n_indices[0]]
                best_overall_chrom = population[0].copy()

            print(
                f"Cycle {cycle + 1:02d}/{self.outer_cycles} "
                f"(Total Gen: {(cycle + 1) * self.g_in:02d}) | "
                f"Best Fitness: {best_overall_fitness:.4f} | "
                f"CV Acc: {best_overall_acc:.4f} | "
                f"Features Kept: {np.sum(best_overall_chrom)}/{n_features}"
            )

        return best_overall_chrom


# --- Reproducing the Paper's Section IV Synthetic Toy Dataset Experiment ---
if __name__ == "__main__":
    # Section IV: 10,000 samples, 50 features.
    # Target y = 1 if mean of first 10 features > 0.5, else 0 (remaining 40 are noise).
    rng = np.random.default_rng(42)
    X_toy = rng.random((2000, 50))  # Using 2,000 samples for fast local execution
    y_toy = (np.mean(X_toy[:, :10], axis=1) > 0.5).astype(int)

    # Baseline accuracy without feature selection
    baseline_acc = np.mean(
        cross_val_score(
            LogisticRegression(max_iter=500), X_toy, y_toy, cv=3, scoring="accuracy"
        )
    )
    print(f"Baseline CV Accuracy (All 50 features): {baseline_acc:.4f}\n")

    start = time.time()
    # Parameters from Section IV: N=20, mu_slow=0.10, mu_fast=1.0, alpha=0.90
    selector = EvolvingFastAndSlowFeatureSelector(
        pop_size=20,
        mu_slow=0.10,
        mu_fast=1.0,
        alpha=0.90,
        g_in=5,
        outer_cycles=4,  # 4 cycles * 5 inner generations = 20 generations total
        estimator=LogisticRegression(max_iter=500),
        cv=3,
        seed=42,
    )

    best_mask = selector.fit(X_toy, y_toy)
    selected_indices = np.where(best_mask == 1)[0]
    true_significant_found = np.sum(best_mask[:10])

    print(f"\nCompleted in {time.time() - start:.2f}s")
    print(f"Total features selected: {len(selected_indices)} / 50")
    print(f"True significant features (0..9) recovered: {true_significant_found} / 10")
    print(f"Selected feature indices: {selected_indices}")

import itertools
import math
import os
import random
import sys
import time


def is_assignment_optimal(C, sigma):
    """
    Checks whether a given assignment sigma is optimal for cost matrix C
    using dual-feasibility / negative-cycle detection (Method A).

    Parameters
    ----------
    C : list of lists (n x n)
        Cost matrix
    sigma : list of length n
        sigma[i] = assigned column for row i (0-based indexing)

    Returns
    -------
    bool
        True if X is optimal, False otherwise
    """

    n = len(C)

    # Node indexing:
    # p_i nodes: 0 .. n-1
    # q_j nodes: n .. 2n-1
    N = 2 * n

    edges = []

    # Inequalities: p_i - q_j <= C[i][j]
    # => edge q_j -> p_i with weight C[i][j]
    for i in range(n):
        for j in range(n):
            edges.append((n + j, i, C[i][j]))

    # Equalities on assigned edges:
    # p_i - q_sigma(i) = C[i][sigma[i]]
    # => q_sigma(i) -> p_i (already added)
    # => p_i -> q_sigma(i) with weight -C[i][sigma[i]]
    for i in range(n):
        j = sigma[i]
        edges.append((i, n + j, -C[i][j]))

    # Bellman-Ford: add super-source implicitly by initializing all distances to 0
    dist = [0.0] * N

    # Relax edges N times
    for _ in range(N):
        updated = False
        for u, v, w in edges:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                updated = True
        if not updated:
            return True  # no negative cycle -> optimal

    # If we can still relax, negative cycle exists
    return False  # not optimal


def random_cost_matrix(n, low=0, high=100, rng=None):
    if rng is None:
        rng = random.Random()
    return [[rng.randint(low, high) for _ in range(n)] for _ in range(n)]


def assignment_cost(C, sigma):
    return sum(C[i][sigma[i]] for i in range(len(C)))


def brute_force_optimal_cost(C):
    n = len(C)
    best = math.inf
    for perm in itertools.permutations(range(n)):
        cost = assignment_cost(C, perm)
        if cost < best:
            best = cost
    return best


def test_small_random_cases(seed=0, trials=50, n_max=6):
    rng = random.Random(seed)
    for n in range(2, n_max + 1):
        for _ in range(trials):
            C = random_cost_matrix(n, rng=rng)
            sigma = list(range(n))
            rng.shuffle(sigma)
            is_opt = is_assignment_optimal(C, sigma)
            best = brute_force_optimal_cost(C)
            sigma_cost = assignment_cost(C, sigma)
            expected = sigma_cost == best
            if is_opt != expected:
                return False, n, C, sigma, best, sigma_cost
    return True, None, None, None, None, None


def benchmark_sizes(sizes, trials=5, seed=0):
    rng = random.Random(seed)
    results = []
    for n in sizes:
        times = []
        for _ in range(trials):
            C = random_cost_matrix(n, rng=rng)
            sigma = list(range(n))
            rng.shuffle(sigma)
            start = time.perf_counter()
            is_assignment_optimal(C, sigma)
            times.append(time.perf_counter() - start)
        avg = sum(times) / len(times)
        results.append((n, avg, min(times), max(times)))
    return results



def main():
    # Use internal verification logic for tests
    try:
        from solver import solve_lap
    except ImportError:
        # Fallback if running as script
        from .solver import solve_lap

    # Adapt solve_lap signature to match legacy test_with_hungarian expectations if needed
    # But actually, let's just rewrite the test_with_hungarian to use solve_lap directly.
    
    pass # Replaced below logic.

def test_with_hungarian(seed=0, trials=20, sizes=None):
    try:
        from solver import solve_lap
    except ImportError:
         sys.path.append(os.path.dirname(os.path.abspath(__file__)))
         from solver import solve_lap

    if sizes is None:
        sizes = [8, 12, 16, 20, 30, 40, 60]
    rng = random.Random(seed)
    for n in sizes:
        for _ in range(trials):
            C = random_cost_matrix(n, rng=rng)
            sigma = list(range(n))
            rng.shuffle(sigma)
            is_opt = is_assignment_optimal(C, sigma)
            
            # Use our unified solver
            opt_assignment, _, _, opt_cost = solve_lap(C)
            
            sigma_cost = assignment_cost(C, sigma)
            expected = sigma_cost == opt_cost
            if is_opt != expected:
                return False, n, C, sigma, opt_assignment, opt_cost, sigma_cost
    return True, None, None, None, None, None, None



if __name__ == "__main__":
    ok, n, C, sigma, best, sigma_cost = test_small_random_cases()
    if not ok:
        print("Test failed")
        print("n:", n)
        sys.exit(1)
    print("All small random tests passed")

    ok, n, C, sigma, opt_assignment, opt_cost, sigma_cost = test_with_hungarian()
    if not ok:
        print("Hungarian-based test failed")
        sys.exit(1)
    print("All Hungarian-based tests passed")

    sizes = [10, 20, 40, 80] # Reduced for quick check
    results = benchmark_sizes(sizes)
    print("\nBenchmark (seconds):")
    print("n,avg,min,max")
    for n, avg, tmin, tmax in results:
        print(f"{n},{avg:.6f},{tmin:.6f},{tmax:.6f}")


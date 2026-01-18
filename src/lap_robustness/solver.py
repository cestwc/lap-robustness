
from typing import List, Tuple
import numpy as np

def solve_lap(cost: List[List[float]]) -> Tuple[List[int], List[float], List[float], float]:
    """
    Hungarian algorithm (minimization) for square matrices.
    Returns:
      assignment: list where assignment[i] = assigned column for row i (0-based)
      u: dual potentials for rows
      v: dual potentials for cols
      min_cost: total minimum cost
    """
    # Ensure cost is a list of lists if it's numpy array
    if hasattr(cost, "tolist"):
        cost = cost.tolist()

    n = len(cost)
    if n == 0 or any(len(row) != n for row in cost):
        raise ValueError("Cost matrix must be non-empty and square (n x n).")

    INF = 10**18

    # 1-indexed arrays to match the standard concise implementation
    u = [0.0] * (n + 1)     # row potentials
    v = [0.0] * (n + 1)     # col potentials
    p = [0] * (n + 1)       # p[j] = row assigned to column j
    way = [0] * (n + 1)     # predecessor columns for augmenting path reconstruction

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)

        while True:
            used[j0] = True
            i0 = p[j0]  # current row
            delta = INF
            j1 = 0

            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j

            # Update potentials
            for j in range(0, n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta

            j0 = j1
            if p[j0] == 0:
                break

        # Augmenting: flip assignments along the found path
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    # Build row->col assignment from p[col]=row
    assignment = [-1] * n
    for j in range(1, n + 1):
        assignment[p[j] - 1] = j - 1

    min_cost = sum(cost[i][assignment[i]] for i in range(n))

    # Duals (drop index 0)
    u_vec = u[1:]
    v_vec = v[1:]

    return assignment, u_vec, v_vec, min_cost

def solve_lap_scipy_interface(C):
    """
    Helper to return a set of assignment tuples and cost (for old code compatibility).
    """
    assignment, u, v, min_cost = solve_lap(C)
    assign_set = set(enumerate(assignment))
    return assign_set, min_cost


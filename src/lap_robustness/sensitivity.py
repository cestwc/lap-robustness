
import numpy as np
import copy
from solver import solve_lap

def compute_sensitivities(C):
    """
    Computes element-wise sensitivities s_ij.
    s_ij = cost_increase if element (i,j) status is flipped (forced vs forbidden).
    """
    n = C.shape[0]
    
    # Solve original
    assignment_list, _, _, base_cost = solve_lap(C)
    
    # Convert assignment to set of tuples for easy lookup
    X_star = set()
    for r, c in enumerate(assignment_list):
        X_star.add((r, c))

    S = np.zeros((n, n))
    INF = 1e16 # Large enough but safe from overflow if added
    
    for i in range(n):
        for j in range(n):
            C_mod = copy.deepcopy(C)
            
            if (i, j) in X_star:
                # If (i,j) is optimal, method checks cost if we FORBID it
                # Set C_mod[i,j] to INF
                C_mod[i, j] = INF
            else:
                # If (i,j) is NOT optimal, method checks cost if we FORCE it
                # Set all others to INF.
                # Reset row i and col j to INF
                C_mod[i, :] = INF
                C_mod[:, j] = INF
                # Restore target
                C_mod[i, j] = C[i, j]
                
            _, _, _, new_cost = solve_lap(C_mod)
            
            # If new_cost is huge, it means no feasible assignment
            if new_cost >= INF/2:
                # Infinite sensitivity?
                diff = np.inf
            else:
                diff = new_cost - base_cost
                if diff < 0: diff = 0.0 # Numerical noise
                
            S[i, j] = diff
            
    return X_star, base_cost, S

def safe_perturbation_bounds(C):
    """
    Compute safe perturbation bounds matrix.
    Returns:
       lower (nxn): max allowable negative perturbation (elements <= 0)
       upper (nxn): max allowable positive perturbation (elements >= 0)
    """
    n = C.shape[0]
    X_star, base_cost, S = compute_sensitivities(C)
    
    # Sufficient condition: |delta| <= S / (2n)
    delta = S / (2 * n)

    lower = -delta
    upper = delta

    return lower, upper

if __name__ == "__main__":
    # Example usage
    C = np.array([
        [91, 33, 15],
        [5, 86, 92],
        [85, 9, 42]
    ], dtype=float)
    
    lower, upper = safe_perturbation_bounds(C)

    print("\nElement-wise perturbation lower bounds:\n", lower)
    print("\nElement-wise perturbation upper bounds:\n", upper)

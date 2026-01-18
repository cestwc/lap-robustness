
import numpy as np
import sys
import os

# Ensure package context
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from solver import solve_lap
from optimality import is_assignment_optimal
from radii import compute_epsilon_inf, compute_epsilon_l2, second_best_gap_l1
from sensitivity import safe_perturbation_bounds

def verify_all_for_matrix(name, C):
    print(f"\n==========================================")
    print(f"VERIFYING: {name}")
    print(f"==========================================")
    C = np.array(C, dtype=float)
    n = C.shape[0]
    
    # 1. Solve
    assignment_list, u, v, min_cost = solve_lap(C)
    print(f"[Solver] Optimal Cost: {min_cost}")
    
    # 2. Check Optimality (Method A)
    # Convert solver assignment (row->col) to list
    is_opt = is_assignment_optimal(C, assignment_list)
    print(f"[Optimality Check] Is solver assignment optimal? {is_opt}")
    if not is_opt:
        print("CRITICAL FAILURE: Solver result flagged as non-optimal!")
        return

    # 3. Compute Radii
    # Helper for matching dictionary needed by old robustness code
    match_row_to_col = {i: assignment_list[i] for i in range(n)}
    
    eps_inf = compute_epsilon_inf(C, match_row_to_col, np.array(u), np.array(v))
    eps_l2 = compute_epsilon_l2(C, match_row_to_col, np.array(u), np.array(v))
    eps_l1 = second_best_gap_l1(C)
    
    print(f"[Radii] L_inf: {eps_inf:.4f} | L_2: {eps_l2:.4f} | L_1 (Gap): {eps_l1:.4f}")
    
    # 4. Compute Sensitivity Bounds
    lower, upper = safe_perturbation_bounds(C)
    min_bound = np.min(upper)
    print(f"[Sensitivity] Min uniform bound: {min_bound:.4f}")
    
    # 5. Verify Robustness Range (Empirical)
    # Test L-infinity bound: Perturb ALL elements by random noise in [-eps_inf, eps_inf] * 0.99
    # Note: L-inf radius bounds MAX element perturbation.
    # Karp's radius guarantees optimal assignment is PRESERVED if ||Delta||_inf < eps_inf.
    
    # Only test if eps > 0
    if eps_inf > 1e-9:
        print(f"[Verify] Testing L-inf radius {eps_inf:.4f} with 10 random trials...")
        passed = True
        for _ in range(10):
            # Uniform noise in [-eps, eps]
            # This corresponds to ||Delta||_inf <= eps
            delta = np.random.uniform(-1, 1, (n, n)) * eps_inf * 0.99
            C_pert = C + delta
            
            # Re-solve
            new_assign, _, _, p_cost = solve_lap(C_pert)
            
            # Check if ORIGINAL assignment is still optimal for C_pert
            # Use optimality check
            if not is_assignment_optimal(C_pert, assignment_list):
                 # Wait, definition: X* remains optimal.
                 # There might be multiple optima.
                 # Optimality check returns True if X* is optimal.
                 print(f"FAILED: Original assignment no longer optimal! Delta max: {np.max(np.abs(delta))}")
                 passed = False
                 break
        if passed: print(">> L-inf Verification PASSED.")
    
    # Test Sensitivity Bounds
    if min_bound > 1e-9:
         print(f"[Verify] Testing Sensitivity Upper Bounds with 10 random trials...")
         passed = True
         for _ in range(10):
             # Element-wise noise scaled by upper bound
             R = np.random.uniform(-1, 1, (n, n))
             delta = R * upper * 0.99
             C_pert = C + delta
             if not is_assignment_optimal(C_pert, assignment_list):
                  print("FAILED: Sensitivity bound violation.")
                  passed = False
                  break
         if passed: print(">> Sensitivity Verification PASSED.")

if __name__ == "__main__":
    np.random.seed(42)
    
    # 1. User Example
    C_user = [[91, 33, 15], [5, 86, 92], [85, 9, 42]]
    verify_all_for_matrix("User Example (3x3)", C_user)
    
    # 2. Hung Example
    C_hung = [[2, 3, 1, 1], [5, 8, 3, 2], [4, 9, 5, 1], [8, 7, 8, 4]]
    verify_all_for_matrix("Hung Example (4x4)", C_hung)
    
    # 3. Random
    C_rand = np.random.rand(5, 5) * 10
    verify_all_for_matrix("Random 5x5", C_rand)


import numpy as np
import copy
from solver import solve_lap

def compute_epsilon_inf(C, match_row_to_col, u, v):
    """
    Computes L-infinity robustness radius using Karp's Minimum Mean Cycle Algorithm.
    """
    n = C.shape[0]
    
    # Reduced costs: c_bar[i,j] = c[i,j] - u[i] - v[j] >= 0
    # For edges in matching, reduced cost is 0.
    # We construct a directed graph where edge i->j has weight c_bar[i,j].
    # But wait, the standard reduction for assignment robustness is:
    # Construct a directed graph G' with nodes 0..n-1.
    # Edge i->j in G' corresponds to replacing matched edge (i, match[i]) with (i,j)
    # followed by a path back?
    # Actually, standard result: Epsilon = 1/2 * MinMeanCycleWeight(G_reduced)
    # where G_reduced has edge i->j with weight c_bar[i,j].
    # But self-loops (i, match[i]) have weight 0 and should be excluded?
    # Yes, we look for ALTERNATING cycles.
    # Effectively, we want cycles in the graph where nodes are rows, 
    # and edge i->j implies we break matching (i, match[i]) and add edge (i, match[j]? No).
    
    # REVISIT LOGIC from previous successful implementation:
    # 1. Permute columns so that match is diagonal (X[i,i] = 1).
    # 2. Then reduced cost matrix W has 0 on diagonal.
    # 3. We ignore diagonal (self-loops).
    # 4. Find min mean cycle in W off-diagonal.
    
    # 1. Permute C to put matching on diagonal
    # match_row_to_col[i] = j means row i matched to col j.
    # We want to reorder columns such that col' k is the one matched to row k.
    # Original col index j = match_row_to_col[k].
    cols_permuted = [match_row_to_col[i] for i in range(n)]
    
    # Reduced costs
    r = C - u[:, None] - v[None, :]
    
    # Permute reduced costs
    W = r[:, cols_permuted]
    
    # Set diagonal to infinity (exclude self-loops which represent keeping the edge)
    np.fill_diagonal(W, np.inf)
    
    # Karp's Algorithm for Minimum Mean Cycle
    # DP: D[k, v] = min weight of walk of length k ending at v
    D = np.full((n + 1, n), np.inf)
    D[0, :] = 0
    
    for k in range(1, n + 1):
        for v_node in range(n):
            # To reach v_node, we come from u_node
            # D[k, v] = min(D[k-1, u] + W[u, v])
            # Vectorized:
            dist = D[k-1, :] + W[:, v_node]
            D[k, v_node] = np.min(dist)
            
    # Compute min mean cycle weight
    # lambda* = min_v max_k (D[n, v] - D[k, v]) / (n - k)
    # We want the min over all v of this max.
    
    # Handle unconnected components / infinity
    valid_v = np.where(D[n, :] < np.inf)[0]
    if len(valid_v) == 0:
        return np.inf # Should not happen if graph is strongly connected or we start from all nodes
        
    min_means = []
    
    for v_node in valid_v:
        max_val = -np.inf
        for k in range(n):
            if D[k, v_node] == np.inf:
                continue
            val = (D[n, v_node] - D[k, v_node]) / (n - k)
            if val > max_val:
                max_val = val
        min_means.append(max_val)
        
    if not min_means:
        return 0.0
        
    mu_star = min(min_means)
    
    # Radius is mu_star / 2
    return mu_star / 2.0

def compute_epsilon_l2(C, match_row_to_col, u, v):
    """
    Computes L2 robustness radius.
    """
    n = C.shape[0]
    cols_permuted = [match_row_to_col[i] for i in range(n)]
    r = C - u[:, None] - v[None, :]
    W = r[:, cols_permuted]
    np.fill_diagonal(W, np.inf)

    # Iterative Min-Plus Multiplication to find shortest cycles of all lengths
    # D[i, j] stores min cost path of length k from i to j
    # Initially for k=1, D = W
    D = W.copy()
    
    epsilon_star = np.inf
    
    # We compute D^(k) for k=1 to n
    # D^(1) is just W.
    
    # Check k=1 cycles? No, diagonal of W is inf.
    
    current_path_matrix = W.copy() # Stores shortest paths of length k
    
    for k in range(1, n + 1):
        # Min cycle of length k is min(diagonal(current_path_matrix))
        min_cycle_cost = np.min(np.diagonal(current_path_matrix))
        
        if min_cycle_cost < np.inf:
            # Epsilon bound for cycle of length k is Cost / sqrt(2*k)
            # Actually strictly it's Cost / sqrt(2*k_edges).
            # Here k is number of edges in reduced graph.
            # Each edge in reduced graph corresponds to 1 swap (remove 1, add 1).
            # So 2 operations per edge. sqrt(2*k). Correct.
            
            val = min_cycle_cost / np.sqrt(2 * k)
            if val < epsilon_star:
                epsilon_star = val
        
        if k < n:
            # Min-plus multiply: Next = Current * W
            # Next[i,j] = min_k (Current[i,k] + W[k,j])
            # Vectorized logic:
            # Expand Current to (n, n, 1) and W to (1, n, n) -> Sum (n,n,n) -> Min axes 1
            expanded_sum = current_path_matrix[:, :, None] + W[None, :, :]
            current_path_matrix = np.min(expanded_sum, axis=1)
            
    if epsilon_star == np.inf:
        return 0.0 # Or appropriate fallback
        
    return epsilon_star

def second_best_gap_l1(C):
    """
    Computes L1 robustness radius (Gap).
    """
    n = C.shape[0]
    
    # Solve original
    # Note: solve_lap returns assignment list (row->col), u, v, cost
    assignment, _, _, best_cost = solve_lap(C)
    
    # assignment is list where assignment[i] = j
    # Convert to set for easier checking?
    row_to_col = assignment
    
    second_best = np.inf
    
    bigM = 1e9 + np.sum(np.abs(C))
    
    # Iterate over all edges in optimal assignment, forbid them one by one
    for i in range(n):
        j = row_to_col[i]
        
        # Create modified cost
        C_forbid = C.copy()
        C_forbid[i, j] = C_forbid[i, j] + bigM
        
        # Solve
        _, _, _, cost = solve_lap(C_forbid)
        
        # Real cost (subtract BigM if we picked it, which implies no other path exists)
        # But if we picked BigM edge, cost would be huge. We ignore huge costs.
        if cost < bigM/2: 
             if cost < second_best:
                 second_best = cost
    
    if second_best == np.inf:
        return 0.0 # Should probably not happen unless n=1
        
    delta = second_best - best_cost
    if delta < 0: delta = 0.0
    return delta

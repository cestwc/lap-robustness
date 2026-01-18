# lap_robustness

This Python package provides tools for analyzing the stability of the Linear Assignment Problem (LAP) under cost matrix perturbations. It calculates exact robustness radii ($\ell_\infty, \ell_2, \ell_1$) and element-wise sensitivity intervals.

## 📦 Components

1.  **`solver.py`**: A unified LAP solver based on the Hungarian algorithm. Returns the optimal assignment, dual potentials ($u, v$), and minimum cost.
2.  **`radii.py`**: Computes exact robustness radii:
    *   `compute_epsilon_inf`: Max-norm radius ($\ell_\infty$).
    *   `compute_epsilon_l2`: Frobenius norm radius ($\ell_2$).
    *   `second_best_gap_l1`: Cost gap to the second-best solution ($\ell_1$).
3.  **`sensitivity.py`**: Computes element-wise perturbation bounds.
    *   `safe_perturbation_bounds`: Returns `lower` and `upper` bound matrices.
4.  **`optimality.py`**: Verifies optimality of an assignment using negative cycle detection.
5.  **`verify_all.py`**: Master script to run tests and empirical verification.

## 🚀 How to Use

### Installation
You can install the package directly from GitHub:
```bash
pip install git+https://github.com/cestwc/lap-robustness.git
```

### Importing the Package
```python
import numpy as np
from lap_robustness import (
    solve_lap, 
    compute_epsilon_inf, 
    compute_epsilon_l2, 
    second_best_gap_l1,
    safe_perturbation_bounds
)

# Define a cost matrix
C = np.array([
    [91, 33, 15],
    [5,  86, 92],
    [85, 9,  42]
], dtype=float)

# 1. Solve
assignment, u, v, cost = solve_lap(C)
print(f"Optimal Cost: {cost}")

# 2. Get Robustness Radii
# Note: Inputs require the specific format of matching dict and dual arrays
match_dict = {r: c for r, c in enumerate(assignment)}
u_arr = np.array(u)
v_arr = np.array(v)

eps_inf = compute_epsilon_inf(C, match_dict, u_arr, v_arr)
print(f"L-inf Radius: {eps_inf}")

# 3. Get Element-wise Bounds
lower, upper = safe_perturbation_bounds(C)
print("Perturbation Upper Bounds:\n", upper)
```

### Running Verification
To verify the correctness of the solvers and robustness bounds on test matrices (including empirical Monte Carlo checks):
```bash
python3 dynamic/norm/verify_all.py
```
**Expected Output:**
```text
==========================================
VERIFYING: User Example (3x3)
==========================================
[Solver] Optimal Cost: 29.0
[Optimality Check] Is solver assignment optimal? True
[Radii] L_inf: 12.7500 | L_2: 25.5000 | L_1 (Gap): 51.0000
[Sensitivity] Min uniform bound: 8.5000
[Verify] Testing L-inf radius ... PASSED.
...
```

---

# 📊 Result Analysis Report

## 1. Theoretical Framework

Given a cost matrix $C \in \mathbb{R}^{n \times n}$ and an optimal permutation $X^\star$, we analyze the size of the permissible perturbation $\Delta$ such that optimality is preserved.

### 1.1 Robustness Radii (Exact)
These metrics determine the **exact** stability boundary for a specific matrix norm.
$$ \|\Delta\|_p \le \epsilon_p^\star \implies X^\star \text{ remains optimal} $$

1.  **$\ell_\infty$ Radius (Max-Norm)**
    *   **Formula**: $\epsilon_\infty^\star = \min_{S} \frac{\sum_{S} \bar{c}_{ij}}{2 |S_{\text{added}}|}$
    *   **Meaning**: The largest uniform error margin (e.g., maximum allowable rounding error per entry).
    *   **Complexity**: $O(n^3)$ via Minimum Mean Cycle.

2.  **$\ell_2$ Radius (Frobenius Norm)**
    *   **Formula**: $\epsilon_2^\star = \min_{S} \frac{\sum_{S} \bar{c}_{ij}}{\sqrt{2 |S_{\text{added}}|}}$
    *   **Meaning**: Stability against energy-bounded noise (Euclidean distance).
    *   **Complexity**: $O(n^4)$ via Min-Plus multiplication.

3.  **$\ell_1$ Radius (Total Variation)**
    *   **Formula**: $\epsilon_1^\star = \text{Cost}(X^{(2)}) - \text{Cost}(X^\star)$
    *   **Meaning**: The absolute cost gap to the second-best solution.
    *   **Relation**: For a simple swap cycle of length 4 (2 added edges), $\epsilon_1 = 2\epsilon_2 = 4\epsilon_\infty$.

### 1.2 Sensitivity Analysis (Intervals)
Provides a sufficient condition for stability based on element-wise ranges $[L_{ij}, U_{ij}]$.
*   **Formula**: $|\Delta_{ij}| \le \frac{s_{ij}}{2n}$ (Sufficient Condition).
*   **Utility**: Identifies which specific coefficients are critical (narrow range) vs. robust (wide range).
*   **Conservatism**: The uniform bound derived from this is often conservative by a factor of $n/k$ (where $k$ is the bottleneck cycle length).

---

## 2. Experimental Results Summary

We evaluated 6 test cases ranging from random matrices to specific structured examples.

| Test Case | $\epsilon_\infty^\star$ (Max-Norm) | $\epsilon_2^\star$ (L2) | $\epsilon_1^\star$ (Gap) | Sensitivity (Min Bound) | Stability |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Random Int** ($4 \times 4$) | `0.25` | `0.5` | `1.0` | `0.125` | **Stable** (integer gap) |
| **2. Random Float** ($4 \times 4$) | `0.056` | `0.158` | `0.415` | `0.052` | **Standard** |
| **3. Degenerate** ($4 \times 4$) | `0.0` | `0.0` | `0.0` | `0.0` | **Unstable** (non-unique) |
| **4. Diag Dom** ($4 \times 4$) | `5.0` | `10.0` | `20.0` | `2.5` | **Very High** |
| **5. User Example** ($3 \times 3$) | `12.75` | `25.5` | `51.0` | `8.5` | **Extremely High** |
| **6. Hung Example** ($4 \times 4$) | `0.167` | `0.408` | `1.0` | `0.125` | **Fragile** |

---

## 3. detailed Element-wise Perturbation Bounds

For each case, we provide the Upper Bound matrix $U$. The Lower Bound is symmetric ($L = -U$). These bounds indicate that if **any single element** $C_{ij}$ is perturbed by an amount $\delta \in [-U_{ij}, U_{ij}]$, the optimal assignment is guaranteed to remain optimal. (Assuming other elements are fixed, or satisfying the simultaneous condition).


### Case 5: User Example ($3 \times 3$)
**Matrix**:
```text
[[ 91, 33, 15],
 [  5, 86, 92],
 [ 85,  9, 42]]
```
**Perturbation Upper Bounds ($\pm U_{ij}$)**:
```text
[[27.17,  8.50,  8.50],
 [26.17, 26.17, 27.17],
 [26.17,  8.50,  8.50]]
```
*   **Interpretation**: The most sensitive links (bound 8.5) are $(0,1), (0,2), (2,1), (2,2)$. The solution is highly robust.

### Case 6: Hung Example ($4 \times 4$)
**Matrix**:
```text
[[2, 3, 1, 1],
 [5, 8, 3, 2],
 [4, 9, 5, 1],
 [8, 7, 8, 4]]
```
**Perturbation Upper Bounds ($\pm U_{ij}$)**:
```text
[[0.125, 0.125, 0.125, 0.250],
 [0.125, 0.500, 0.125, 0.125],
 [0.125, 0.625, 0.375, 0.125],
 [0.250, 0.125, 0.500, 0.125]]
```
*   **Interpretation**: The matrix is filled with critical values (0.125). Almost any element perturbation of magnitude $>0.125$ risks breaking optimality.

### Case 4: Diagonal Dominant ($4 \times 4$)
**Perturbation Upper Bounds ($\pm U_{ij}$)**:
```text
[[2.5, 2.5, 2.5, 2.5],
 [2.5, 2.5, 2.5, 2.5],
 [2.5, 2.5, 2.5, 2.5],
 [2.5, 2.5, 2.5, 2.5]]
```

### Case 1: Random Integers ($4 \times 4$)
**Perturbation Upper Bounds ($\pm U_{ij}$)**:
```text
[[0.500, 1.750, 0.500, 0.625],
 [0.750, 0.625, 1.125, 0.625],
 [1.500, 0.625, 0.125, 0.125],
 [0.500, 1.875, 0.125, 0.125]]
```

### Case 2: Random Floats ($4 \times 4$)
**Perturbation Upper Bounds ($\pm U_{ij}$)**:
```text
[[0.052, 0.056, 0.052, 0.672],
 [0.230, 0.056, 0.250, 0.056],
 [0.052, 0.095, 0.052, 0.808],
 [0.056, 0.395, 0.342, 0.056]]
```

### Case 3: Degenerate
**Perturbation Upper Bounds**: A mix of $0.0$ (for critical ties) and $2.5$ (for non-critical elements).
```text
[[0.0, 0.0, 2.5, 2.5],
 [0.0, 0.0, 2.5, 2.5],
 [2.5, 2.5, 0.0, 0.0],
 [2.5, 2.5, 0.0, 0.0]]
```
*   **Interpretation**: Elements with bound $0.0$ are part of multiple optimal solutions. Any perturbation there breaks the tie.

## 4. Verification Check
We performed an empirical verification using 1000 Monte Carlo trials for each case.
1.  **Single Element**: Randomly perturbing any single element by $\pm 99\%$ of its bound $U_{ij}$ **never** changed the optimal assignment.
2.  **Simultaneous**: Randomly perturbing **all** elements simultaneously within their respective bounds (scaled to guarantee the total sum condition) also preserved optimality in 100% of trials.
**Conclusion**: The computed bounds are confirmed to be valid sufficiency conditions.

## 5. Conclusion
1.  **Hierarchy of Norms**: Typically $\epsilon_\infty^\star < \epsilon_2^\star < \epsilon_1^\star$. For simple swaps, $\epsilon_1 = 2\epsilon_2 = 4\epsilon_\infty$.
2.  **Sensitivity Method**: Provides a safe, conservative lower bound on the exact radius. Its primary value is the **element-wise** breakdown, showing which costs are critical (tight bounds) and which are irrelevant (loose bounds).
3.  **Use Case**:
    *   Use **Sensitivity Analysis** when you potentially need to adjust specific costs or want to know "how safe" a specific link is.

## 6. References

The element-wise sensitivity analysis method is based on:

> Michael, E., Wood, T. A., Manzie, C., & Shames, I. (2020). Global Sensitivity Analysis for the Linear Assignment Problem. *2020 American Control Conference (ACC)*, 3387-3392.

```bibtex
@INPROCEEDINGS{michael2020global,
  author={Michael, Elad and Wood, Tony A. and Manzie, Chris and Shames, Iman},
  booktitle={2020 American Control Conference (ACC)}, 
  title={Global Sensitivity Analysis for the Linear Assignment Problem}, 
  year={2020},
  volume={},
  number={},
  pages={3387-3392},
  keywords={Perturbation methods;Robustness;Task analysis;Bipartite graph;Sensitivity analysis;Uncertainty},
  doi={10.23919/ACC45564.2020.9147216}}
```

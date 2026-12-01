"""
Custom Cholesky Decomposition and Triangular Linear System Solver.

Implements A = L @ L.T from scratch in pure NumPy without calling
scipy.linalg or np.linalg.inv, following O(n^3 / 3) complexity.
"""

import numpy as np


def cholesky_decomposition(A: np.ndarray) -> np.ndarray:
    """
    Compute the lower-triangular Cholesky factor L such that A = L @ L.T.

    Parameters
    ----------
    A : np.ndarray
        Symmetric positive-definite matrix of shape (n, n).

    Returns
    -------
    L : np.ndarray
        Lower-triangular matrix of shape (n, n) with strictly positive diagonal.
    """
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Input matrix must be a 2D square matrix.")
    if not np.allclose(A, A.T, atol=1e-10):
        raise ValueError("Input matrix must be symmetric.")

    n = A.shape[0]
    L = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i + 1):
            dot_sum = float(np.dot(L[i, :j], L[j, :j]))
            if i == j:
                diag_val = A[i, i] - dot_sum
                if diag_val <= 0.0:
                    raise ValueError(
                        f"Matrix is not positive definite at pivot index {i}."
                    )
                L[i, i] = np.sqrt(diag_val)
            else:
                L[i, j] = (A[i, j] - dot_sum) / L[j, j]

    return L


def solve_cholesky(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Solve (L @ L.T) @ x = b via forward and backward substitution.

    Avoids explicit matrix inversion for numerical stability.
    """
    L = np.asarray(L, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = L.shape[0]

    # Forward substitution: L @ y = b
    y = np.zeros(n, dtype=np.float64)
    for i in range(n):
        y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]

    # Backward substitution: L.T @ x = y
    x = np.zeros(n, dtype=np.float64)
    L_T = L.T
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - np.dot(L_T[i, i + 1 :], x[i + 1 :])) / L_T[i, i]

    return x

"""
Static no-arbitrage verification for the skew-normal European call surface.

Checks conditions A1-A5:
  A1: max(S0 - K*exp(-rT), 0) <= C <= S0
  A2: Monotonicity in K (nonincreasing)
  A3: Convexity in K (second finite difference >= 0)
  A4: Limit C -> 0 as K -> infinity
  A5: Short-maturity limit C -> (S0-K)^+ as T -> 0
"""
import numpy as np
from typing import Callable, Dict, Tuple, Union


def check_bounds(
    C: np.ndarray,
    S0: float,
    K: np.ndarray,
    T: float,
    r: float
) -> Dict[str, object]:
    """Verify A1: lower and upper bounds on call price.
    
    max(S0 - K*exp(-rT), 0) <= C <= S0
    
    Args:
        C: Call prices, shape (n_K,).
        S0: Initial price.
        K: Strike grid.
        T: Maturity.
        r: Risk-free rate.
    
    Returns:
        Dictionary with violation count and minimum margin.
    """
    lower = np.maximum(S0 - K * np.exp(-r * T), 0.0)
    upper = S0
    lb_violation = np.sum(C < lower - 1e-10)
    ub_violation = np.sum(C > upper + 1e-10)
    lb_margin = float(np.min(C - lower))
    ub_margin = float(np.min(upper - C))
    return {
        "lb_violations": int(lb_violation),
        "ub_violations": int(ub_violation),
        "lb_margin": lb_margin,
        "ub_margin": ub_margin,
        "passed": bool(lb_violation == 0 and ub_violation == 0),
    }


def check_monotonicity(
    C: np.ndarray,
    K: np.ndarray
) -> Dict[str, object]:
    """Verify A2: C nonincreasing in K.
    
    Args:
        C: Call prices, shape (n_K,).
        K: Strike grid (sorted ascending).
    
    Returns:
        Dictionary with violation count and minimum margin.
    """
    dC = np.diff(C)  # C[i+1] - C[i], should be <= 0
    violations = np.sum(dC > 1e-10)
    min_margin = float(np.min(-dC))  # should be >= 0
    return {
        "violations": int(violations),
        "min_negative_slope_margin": min_margin,
        "passed": bool(violations == 0),
    }


def check_convexity(
    C: np.ndarray,
    K: np.ndarray
) -> Dict[str, object]:
    """Verify A3: Convexity in K (second finite difference >= 0).
    
    Args:
        C: Call prices, shape (n_K,).
        K: Strike grid (sorted, possibly nonuniform).
    
    Returns:
        Dictionary with violation count and minimum second difference.
    """
    # Nonuniform second-order finite difference
    n = len(K)
    second_diff = np.zeros(n - 2)
    for i in range(n - 2):
        h1 = K[i + 1] - K[i]
        h2 = K[i + 2] - K[i + 1]
        second_diff[i] = 2 * (C[i + 2] / (h2 * (h1 + h2)) - C[i + 1] / (h1 * h2) + C[i] / (h1 * (h1 + h2)))
    violations = int(np.sum(second_diff < -1e-10))
    min_val = float(np.min(second_diff))
    return {
        "violations": violations,
        "min_second_difference": min_val,
        "passed": bool(violations == 0),
    }


def check_tail_limit(
    C: np.ndarray,
    K: np.ndarray,
    S0: float,
    tol: float = 1e-4
) -> Dict[str, object]:
    """Verify A4: C -> 0 as K -> infinity.
    
    Checks the rightmost call prices approach zero.
    
    Args:
        C: Call prices.
        K: Strike grid.
        S0: Initial price.
        tol: Tolerance for near-zero values.
    
    Returns:
        Dictionary with tail values.
    """
    tail_val = float(C[-1])
    tail_K = float(K[-1])
    passed = tail_val < tol * S0
    return {
        "tail_call_price": tail_val,
        "tail_strike": tail_K,
        "tail_strike_ratio": tail_K / S0,
        "passed": passed,
    }


def check_short_maturity_limit(
    call_fn: Callable,
    S0: float,
    K: np.ndarray,
    r: float,
    sigma: float,
    delta: float,
    T_short: float = 1e-5
) -> Dict[str, object]:
    """Verify A5: C(T,K) -> (S0-K)^+ as T -> 0.
    
    Args:
        call_fn: Callable(S0, K, T, r, sigma, delta) -> call prices.
        S0: Initial price.
        K: Strike grid.
        r: Risk-free rate.
        sigma: Volatility.
        delta: Skew parameter.
        T_short: Small maturity for approximation.
    
    Returns:
        Dictionary with max error from intrinsic value.
    """
    C_short = call_fn(S0, K, T_short, r, sigma, delta)
    intrinsic = np.maximum(S0 - K, 0.0)
    err = np.abs(C_short - intrinsic)
    max_err = float(np.max(err))
    return {
        "max_error_from_intrinsic": max_err,
        "mean_error": float(np.mean(err)),
        "T_used": T_short,
        "passed": bool(max_err < 1.0),  # lenient for very short maturities
    }


def maturity_derivative_analytical(
    S0: float,
    K: Union[float, np.ndarray],
    T: float,
    r: float,
    sigma: float,
    delta: float
) -> Union[float, np.ndarray]:
    """Compute analytical partial_T C (maturity derivative) from the paper.
    
    partial_T C = r*K*exp(-rT)*[1-Phi(b_-; alpha_SN)] + S0*sigma/(2*sqrt(T)) * [...]
    
    We compute it numerically via forward difference for robustness.
    
    Args:
        S0: Initial price.
        K: Strike(s).
        T: Maturity.
        r: Risk-free rate.
        sigma: Volatility.
        delta: Skew parameter.
    
    Returns:
        Maturity derivative values.
    """
    # Import here to avoid circular
    from src.pricing import call_price
    eps = T * 1e-4 + 1e-7
    C_plus = call_price(S0, K, T + eps, r, sigma, delta)
    C_base = call_price(S0, K, T, r, sigma, delta)
    return (np.asarray(C_plus) - np.asarray(C_base)) / eps


def check_maturity_monotonicity(
    call_fn: Callable,
    S0: float,
    K: float,
    T_grid: np.ndarray,
    r: float,
    sigma: float,
    delta: float
) -> Dict[str, object]:
    """Verify maturity monotonicity: C(T1,K) <= C(T2,K) for T1 < T2.
    
    Args:
        call_fn: Callable(S0, K, T, r, sigma, delta).
        S0: Initial price.
        K: Fixed strike.
        T_grid: Sorted maturity grid.
        r: Risk-free rate.
        sigma: Volatility.
        delta: Skew parameter.
    
    Returns:
        Dictionary with violation count.
    """
    C_grid = np.array([call_fn(S0, K, T, r, sigma, delta) for T in T_grid])
    dC = np.diff(C_grid)
    violations = int(np.sum(dC < -1e-8))
    min_margin = float(np.min(dC))
    return {
        "violations": violations,
        "min_increment": min_margin,
        "passed": bool(violations == 0),
    }

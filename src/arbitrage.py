"""
Azzalini Geometric Skew Brownian Motion (AGSBM) - Increasing Arbitrage via Local Time.

S_t^A = S0 * exp(mu*t + sigma * X_t^A)
X_t^A = sqrt(1-delta^2)*W1_t + delta*|W2_t|

By Tanaka's formula: |W2_t| = int_0^t sgn(W2_s) dW2_s + L_t^{W2}
So X_t^A = W_tilde_t + delta * L_t^{W2}

The arbitrage strategy H_t = sgn(delta)/S_t^A * 1_{W2_t=0} generates
gains G_t = sigma * |delta| * L_t^{W2} (nondecreasing).
"""
import numpy as np
from typing import Tuple, Optional


def simulate_brownian_paths(
    T: float,
    N: int,
    n_paths: int = 1,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate two independent Brownian motion paths on [0, T].
    
    Args:
        T: Time horizon.
        N: Number of time steps.
        n_paths: Number of independent path simulations.
        seed: Random seed.
    
    Returns:
        t_grid: Time grid of shape (N+1,).
        W1: Brownian path for W1, shape (n_paths, N+1).
        W2: Brownian path for W2, shape (n_paths, N+1).
    """
    rng = np.random.default_rng(seed)
    dt = T / N
    sqrt_dt = np.sqrt(dt)
    t_grid = np.linspace(0, T, N + 1)
    
    dW1 = rng.normal(0.0, sqrt_dt, size=(n_paths, N))
    dW2 = rng.normal(0.0, sqrt_dt, size=(n_paths, N))
    
    W1 = np.zeros((n_paths, N + 1))
    W2 = np.zeros((n_paths, N + 1))
    W1[:, 1:] = np.cumsum(dW1, axis=1)
    W2[:, 1:] = np.cumsum(dW2, axis=1)
    
    return t_grid, W1, W2


def construct_agsbm(
    W1: np.ndarray,
    W2: np.ndarray,
    S0: float,
    sigma: float,
    delta: float,
    mu: float,
    t_grid: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct AGSBM price and log-price paths.
    
    X_t^A = sqrt(1-delta^2)*W1_t + delta*|W2_t|
    S_t^A = S0 * exp(mu*t + sigma*X_t^A)
    
    Args:
        W1: First Brownian path, shape (n_paths, N+1).
        W2: Second Brownian path, shape (n_paths, N+1).
        S0: Initial price.
        sigma: Volatility parameter.
        delta: Skew parameter.
        mu: Drift parameter.
        t_grid: Time grid, shape (N+1,).
    
    Returns:
        X: Log-price paths, shape (n_paths, N+1).
        S: Price paths, shape (n_paths, N+1).
    """
    # X_t^A = sqrt(1-delta^2)*W1 + delta*|W2|
    X = np.sqrt(1.0 - delta**2) * W1 + delta * np.abs(W2)
    # S_t^A = S0 * exp(mu*t + sigma*X)
    S = S0 * np.exp(mu * t_grid[np.newaxis, :] + sigma * X)
    return X, S


def estimate_local_time(
    W2: np.ndarray,
    t_grid: np.ndarray,
    eps: float
) -> np.ndarray:
    """Estimate local time L_t^{W2} at zero using epsilon-tube occupation measure.
    
    L_t^{(eps)} = (1/(2*eps)) * sum_{i: |W2_{t_i}| < eps} * dt
    
    This is an approximation: as eps -> 0 and dt -> 0, converges to local time.
    
    Args:
        W2: Brownian path, shape (n_paths, N+1).
        t_grid: Time grid, shape (N+1,).
        eps: Tube half-width.
    
    Returns:
        Cumulative local time estimate, shape (n_paths, N+1).
    """
    dt = t_grid[1] - t_grid[0]
    # Indicator: is |W2| <= eps at each time?
    in_tube = (np.abs(W2) <= eps).astype(float)  # (n_paths, N+1)
    # Cumulative sum approximates L_t^eps = (1/(2*eps)) * int_0^t 1_{|W2_s|<=eps} ds
    cumulative = np.cumsum(in_tube * dt, axis=1) / (2.0 * eps)
    return cumulative


def compute_arbitrage_gains(
    S: np.ndarray,
    W2: np.ndarray,
    delta: float,
    eps: float,
    t_grid: np.ndarray
) -> np.ndarray:
    """Compute discrete self-financing arbitrage gains.
    
    H_{t_i}^{(eps)} = sgn(delta) / S_{t_i}^A * 1_{|W2_{t_i}| <= eps}
    G_t^{(eps)} = sum H_{t_i}^{(eps)} * (S_{t_{i+1}} - S_{t_i})
    
    Uses left-endpoint predictable holdings for self-financing property.
    
    Args:
        S: Price paths, shape (n_paths, N+1).
        W2: Brownian path, shape (n_paths, N+1).
        delta: Skew parameter.
        eps: Tube half-width for zero-set approximation.
        t_grid: Time grid.
    
    Returns:
        Cumulative gains process, shape (n_paths, N+1).
    """
    sgn_delta = np.sign(delta)
    # Holdings at time t_i (left endpoint, predictable)
    # H_{t_i} = sgn(delta)/S_{t_i} * 1_{|W2_{t_i}| <= eps}
    in_tube = (np.abs(W2[:, :-1]) <= eps).astype(float)  # (n_paths, N)
    H = sgn_delta / S[:, :-1] * in_tube  # (n_paths, N)
    
    # Gains increment: H_{t_i} * (S_{t_{i+1}} - S_{t_i})
    dS = S[:, 1:] - S[:, :-1]  # (n_paths, N)
    gain_increments = H * dS  # (n_paths, N)
    
    gains = np.zeros((S.shape[0], S.shape[1]))
    gains[:, 1:] = np.cumsum(gain_increments, axis=1)
    return gains


def monotonicity_diagnostics(
    gains: np.ndarray
) -> dict:
    """Compute monotonicity diagnostics for the gain process.
    
    Args:
        gains: Gain process, shape (n_paths, N+1).
    
    Returns:
        Dictionary with fraction_negative_increments, min_increment, terminal_positivity.
    """
    increments = np.diff(gains, axis=1)  # (n_paths, N)
    n_total = increments.size
    n_negative = np.sum(increments < 0)
    min_increment = float(np.min(increments))
    terminal_gain = gains[:, -1]
    terminal_positivity_freq = float(np.mean(terminal_gain > 0))
    
    return {
        "fraction_negative_increments": float(n_negative / n_total),
        "min_increment": min_increment,
        "terminal_positivity_frequency": terminal_positivity_freq,
        "mean_terminal_gain": float(np.mean(terminal_gain)),
        "std_terminal_gain": float(np.std(terminal_gain)),
    }

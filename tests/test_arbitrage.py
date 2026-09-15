"""
Tests for src/arbitrage.py — AGSBM local time and gain process.
"""
import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.arbitrage import (
    simulate_brownian_paths, construct_agsbm, estimate_local_time,
    compute_arbitrage_gains, monotonicity_diagnostics
)


def test_brownian_paths_shape():
    """Simulated paths should have correct shapes."""
    T, N, n_paths = 1.0, 100, 5
    t_grid, W1, W2 = simulate_brownian_paths(T, N, n_paths, seed=42)
    assert t_grid.shape == (N + 1,)
    assert W1.shape == (n_paths, N + 1)
    assert W2.shape == (n_paths, N + 1)


def test_brownian_paths_start_at_zero():
    """Both Brownian paths should start at 0."""
    t_grid, W1, W2 = simulate_brownian_paths(1.0, 200, 3, seed=1)
    np.testing.assert_array_equal(W1[:, 0], 0.0)
    np.testing.assert_array_equal(W2[:, 0], 0.0)


def test_brownian_variance():
    """W_T ~ N(0, T), so var ≈ T."""
    T, N, n = 2.0, 5000, 2000
    t_grid, W1, W2 = simulate_brownian_paths(T, N, n, seed=7)
    terminal_var_W1 = np.var(W1[:, -1])
    terminal_var_W2 = np.var(W2[:, -1])
    assert abs(terminal_var_W1 - T) < 0.1, f"W1 var={terminal_var_W1}, T={T}"
    assert abs(terminal_var_W2 - T) < 0.1, f"W2 var={terminal_var_W2}, T={T}"


def test_agsbm_initial_price():
    """S_0 = S0."""
    S0, sigma, delta, mu = 100.0, 0.5, -0.6, 0.0
    T, N = 1.0, 100
    t_grid, W1, W2 = simulate_brownian_paths(T, N, 3, seed=5)
    X, S = construct_agsbm(W1, W2, S0, sigma, delta, mu, t_grid)
    np.testing.assert_allclose(S[:, 0], S0, rtol=1e-12)


def test_agsbm_log_price_formula():
    """X_t = sqrt(1-d^2)*W1 + d*|W2| pointwise."""
    delta = 0.6
    t_grid, W1, W2 = simulate_brownian_paths(1.0, 50, 2, seed=3)
    X, S = construct_agsbm(W1, W2, 100.0, 0.5, delta, 0.0, t_grid)
    expected_X = np.sqrt(1.0 - delta**2) * W1 + delta * np.abs(W2)
    np.testing.assert_allclose(X, expected_X, rtol=1e-12)


def test_local_time_nonnegative():
    """Local time estimator should be nonnegative."""
    T, N = 1.0, 1000
    t_grid, W1, W2 = simulate_brownian_paths(T, N, 3, seed=10)
    dt = T / N
    eps = dt ** 0.45
    Lt = estimate_local_time(W2, t_grid, eps)
    assert np.all(Lt >= 0.0), "Local time should be nonnegative"


def test_local_time_nondecreasing():
    """Local time should be nondecreasing over time."""
    T, N = 1.0, 1000
    t_grid, W1, W2 = simulate_brownian_paths(T, N, 2, seed=20)
    dt = T / N
    eps = dt ** 0.45
    Lt = estimate_local_time(W2, t_grid, eps)
    diffs = np.diff(Lt, axis=1)
    assert np.all(diffs >= -1e-12), "Local time should be nondecreasing"


def test_gains_start_at_zero():
    """Gain process should start at 0."""
    T, N = 1.0, 500
    n_paths = 3
    delta = -0.6
    t_grid, W1, W2 = simulate_brownian_paths(T, N, n_paths, seed=30)
    _, S = construct_agsbm(W1, W2, 100.0, 0.5, delta, 0.0, t_grid)
    eps = (T / N) ** 0.45
    Gt = compute_arbitrage_gains(S, W2, delta, eps, t_grid)
    np.testing.assert_array_equal(Gt[:, 0], 0.0)


def test_monotonicity_diagnostics_keys():
    """monotonicity_diagnostics should return expected keys."""
    gains = np.cumsum(np.abs(np.random.randn(3, 100)), axis=1)
    gains = np.hstack([np.zeros((3, 1)), gains])
    diag = monotonicity_diagnostics(gains)
    required_keys = {
        'fraction_negative_increments', 'min_increment',
        'terminal_positivity_frequency', 'mean_terminal_gain', 'std_terminal_gain'
    }
    assert required_keys.issubset(set(diag.keys()))


def test_monotonicity_perfect_monotone():
    """A perfectly nondecreasing gain should have 0 violations."""
    gains = np.cumsum(np.abs(np.random.randn(5, 200)), axis=1)
    gains = np.hstack([np.zeros((5, 1)), gains])
    diag = monotonicity_diagnostics(gains)
    assert diag['fraction_negative_increments'] == pytest.approx(0.0, abs=1e-12)
    assert diag['min_increment'] >= 0.0

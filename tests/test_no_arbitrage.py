"""
Tests for src/no_arbitrage.py — static no-arbitrage checks.
"""
import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.no_arbitrage import (
    check_bounds, check_monotonicity, check_convexity,
    check_tail_limit, check_short_maturity_limit, maturity_derivative_analytical,
    check_maturity_monotonicity
)
from src.pricing import call_price


S0 = 100.0
sigma = 0.5
r = 0.0
T = 1.0
K_grid = np.linspace(70, 150, 40)


def _get_calls(delta: float) -> np.ndarray:
    return np.array([call_price(S0, K, T, r, sigma, delta) for K in K_grid])


# --- check_bounds ---

def test_bounds_all_deltas():
    """A1: Bounds should hold for all tested delta values."""
    for delta in [-0.6, 0.0, 0.6]:
        C = _get_calls(delta)
        result = check_bounds(C, S0, K_grid, T, r)
        assert result['passed'], f"Bound violation for delta={delta}: {result}"


def test_bounds_keys_present():
    """check_bounds should return all required keys."""
    C = _get_calls(0.0)
    result = check_bounds(C, S0, K_grid, T, r)
    assert 'lb_violations' in result
    assert 'ub_violations' in result
    assert 'passed' in result


def test_bounds_decreasing_strike():
    """Lower bound decreases with K."""
    lower = np.maximum(S0 - K_grid * np.exp(-r * T), 0.0)
    diffs = np.diff(lower)
    # For large K, lower bound = 0; for small K, positive
    assert lower[0] > lower[-1] or lower[-1] == 0.0


# --- check_monotonicity ---

def test_monotonicity_all_deltas():
    """A2: Call should be nonincreasing in K."""
    for delta in [-0.6, 0.0, 0.6]:
        C = _get_calls(delta)
        result = check_monotonicity(C, K_grid)
        assert result['passed'], f"Monotonicity violation for delta={delta}"


def test_monotonicity_fails_for_increasing():
    """Should detect violation for an artificially increasing price sequence."""
    C_bad = np.linspace(10, 20, 40)  # increasing — wrong
    result = check_monotonicity(C_bad, K_grid)
    assert result['violations'] > 0


# --- check_convexity ---

def test_convexity_all_deltas():
    """A3: Convexity in K should hold."""
    for delta in [-0.6, 0.0, 0.6]:
        C = _get_calls(delta)
        result = check_convexity(C, K_grid)
        assert result['passed'], (
            f"Convexity violation for delta={delta}: "
            f"violations={result['violations']}, min_diff={result['min_second_difference']}"
        )


# --- check_tail_limit ---

def test_tail_limit_all_deltas():
    """A4: For K >> S0, call should be near zero.
    
    K must extend far into the tail (K/S0 >= 10) so that BS/skewnormal
    call price is smaller than tol*S0 = 1e-4 * 100 = 0.01.
    """
    K_wide = np.linspace(70, 1500, 120)
    for delta in [-0.6, 0.0, 0.6]:
        C_wide = np.array([call_price(S0, K, T, r, sigma, delta) for K in K_wide])
        result = check_tail_limit(C_wide, K_wide, S0)
        assert result['passed'], f"Tail limit failed for delta={delta}: {result}"


# --- maturity_derivative ---

def test_maturity_derivative_nonneg():
    """Maturity derivative should be >= 0 (call price increases with T)."""
    K_test = np.array([90.0, 100.0, 110.0])
    for delta in [-0.6, 0.0, 0.6]:
        dT = maturity_derivative_analytical(S0, K_test, 1.0, r, sigma, delta)
        assert np.all(np.asarray(dT) >= -1e-4), (
            f"Negative maturity derivative for delta={delta}: {dT}"
        )


def test_maturity_derivative_shape():
    """maturity_derivative_analytical should return array of correct shape."""
    K_test = np.array([90.0, 100.0, 110.0])
    dT = maturity_derivative_analytical(S0, K_test, 1.0, r, sigma, 0.0)
    assert len(np.asarray(dT)) == 3


# --- check_maturity_monotonicity ---

def test_maturity_monotonicity_all_deltas():
    """C(T1, K) <= C(T2, K) for T1 < T2."""
    T_grid = np.array([0.1, 0.25, 0.5, 1.0, 2.0])
    for delta in [-0.6, 0.0, 0.6]:
        result = check_maturity_monotonicity(call_price, S0, 100.0, T_grid, r, sigma, delta)
        assert result['passed'], f"Maturity monotonicity failed for delta={delta}"

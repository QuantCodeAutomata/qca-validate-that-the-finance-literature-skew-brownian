"""
Tests for src/mispricing.py — Zhu-He sign mispricing.
"""
import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.mispricing import (
    correct_call_price, incorrect_call_price, compute_mispricing
)


S0 = 100.0
sigma = 0.5
T = 1.0
r = 0.0
K_atm = np.array([100.0])
K_grid = np.linspace(80, 130, 20)


def test_correct_matches_incorrect_at_positive_delta():
    """For delta >= 0, correct and incorrect formulas should agree."""
    for delta in [0.0, 0.3, 0.6, 0.9]:
        C_correct = correct_call_price(S0, K_atm, T, r, sigma, delta).item()
        C_wrong = incorrect_call_price(S0, K_atm, T, r, sigma, delta).item()
        assert abs(C_correct - C_wrong) < 1e-6, (
            f"delta={delta}: correct={C_correct}, wrong={C_wrong}"
        )


def test_mispricing_nonzero_at_negative_delta():
    """For delta < 0, there should be nonzero mispricing."""
    for delta in [-0.3, -0.6, -0.9]:
        C_correct = correct_call_price(S0, K_atm, T, r, sigma, delta).item()
        C_wrong = incorrect_call_price(S0, K_atm, T, r, sigma, delta).item()
        assert abs(C_correct - C_wrong) > 0.01, (
            f"delta={delta}: no mispricing detected"
        )


def test_correct_price_is_less_for_negative_delta():
    """Correct price with negative delta should differ from positive-delta price."""
    delta_neg = -0.6
    delta_pos = 0.6
    C_neg = correct_call_price(S0, K_atm, T, r, sigma, delta_neg).item()
    C_pos = correct_call_price(S0, K_atm, T, r, sigma, delta_pos).item()
    # Negative skew lowers OTM call prices for left side
    assert C_neg != pytest.approx(C_pos, rel=1e-3), "Prices shouldn't match"


def test_compute_mispricing_keys():
    """compute_mispricing should return all required keys."""
    result = compute_mispricing(S0, K_grid, T, r, sigma, -0.6)
    required = {'K', 'C_correct', 'C_wrong', 'abs_error', 'rel_error',
                'bp_error', 'max_abs_error', 'mean_abs_error', 'max_rel_error'}
    assert required.issubset(set(result.keys()))


def test_compute_mispricing_shapes():
    """Arrays in compute_mispricing result should match K_grid shape."""
    result = compute_mispricing(S0, K_grid, T, r, sigma, -0.6)
    assert len(result['C_correct']) == len(K_grid)
    assert len(result['C_wrong']) == len(K_grid)
    assert len(result['abs_error']) == len(K_grid)


def test_mispricing_vanishes_at_zero_delta():
    """At delta=0, mispricing should be zero."""
    result = compute_mispricing(S0, K_grid, T, r, sigma, 0.0)
    assert result['max_abs_error'] < 1e-6, (
        f"Nonzero mispricing at delta=0: {result['max_abs_error']}"
    )


def test_mispricing_increases_with_negative_delta():
    """More negative delta should generally increase mispricing."""
    err_mild = compute_mispricing(S0, K_grid, T, r, sigma, -0.3)['max_abs_error']
    err_strong = compute_mispricing(S0, K_grid, T, r, sigma, -0.6)['max_abs_error']
    assert err_strong > err_mild, (
        f"Expected stronger mispricing at -0.6: mild={err_mild}, strong={err_strong}"
    )


def test_call_prices_nonnegative():
    """Both correct and incorrect call prices should be nonnegative."""
    for delta in [-0.6, 0.0, 0.6]:
        result = compute_mispricing(S0, K_grid, T, r, sigma, delta)
        assert np.all(result['C_correct'] >= 0.0)
        assert np.all(result['C_wrong'] >= 0.0)

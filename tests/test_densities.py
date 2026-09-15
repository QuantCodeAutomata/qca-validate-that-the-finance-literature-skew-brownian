"""
Tests for src/densities.py — ASBM vs IMSBM marginal densities.
"""
import numpy as np
import pytest
from scipy.stats import norm

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.densities import (
    alpha_sn_from_delta, asbm_density, imsbm_density,
    asbm_sign_probability, imsbm_sign_probability_from_delta,
    density_l1_difference, density_sup_norm_difference,
    simulate_asbm, simulate_imsbm
)


# --- alpha_sn_from_delta ---

def test_alpha_sn_delta_zero():
    """alpha_SN should be 0 for delta=0."""
    assert alpha_sn_from_delta(0.0) == pytest.approx(0.0, abs=1e-12)


def test_alpha_sn_positive():
    """alpha_SN = delta/sqrt(1-delta^2) for delta=0.5."""
    expected = 0.5 / np.sqrt(1.0 - 0.25)
    assert alpha_sn_from_delta(0.5) == pytest.approx(expected, rel=1e-10)


def test_alpha_sn_negative():
    """alpha_SN should be negative for negative delta."""
    assert alpha_sn_from_delta(-0.6) < 0.0


def test_alpha_sn_invalid_delta():
    """Should raise ValueError for |delta| >= 1."""
    with pytest.raises(ValueError):
        alpha_sn_from_delta(1.0)
    with pytest.raises(ValueError):
        alpha_sn_from_delta(-1.0)
    with pytest.raises(ValueError):
        alpha_sn_from_delta(1.5)


# --- asbm_density ---

def test_asbm_density_normalization():
    """ASBM density should integrate to 1."""
    for delta in [-0.6, 0.0, 0.6]:
        for t in [0.5, 1.0, 2.0]:
            x = np.linspace(-10 * np.sqrt(t), 10 * np.sqrt(t), 2000)
            q = asbm_density(x, t, delta)
            integral = np.trapz(q, x)
            assert abs(integral - 1.0) < 1e-3, f"delta={delta}, t={t}: norm={integral}"


def test_asbm_density_nonnegative():
    """ASBM density should be nonnegative everywhere."""
    x = np.linspace(-5, 5, 200)
    for delta in [-0.9, -0.3, 0.0, 0.3, 0.9]:
        q = asbm_density(x, 1.0, delta)
        assert np.all(q >= 0.0), f"Negative density for delta={delta}"


def test_asbm_density_symmetric_at_delta_zero():
    """At delta=0, ASBM density = standard N(0,t) density."""
    t = 1.0
    x = np.linspace(-4, 4, 200)
    q = asbm_density(x, t, 0.0)
    # N(0,t) density
    gaussian = norm.pdf(x, loc=0, scale=np.sqrt(t))
    np.testing.assert_allclose(q, gaussian, rtol=1e-8)


def test_asbm_density_invalid_t():
    """Should raise ValueError for t <= 0."""
    with pytest.raises(ValueError):
        asbm_density(np.array([0.0]), 0.0, 0.5)
    with pytest.raises(ValueError):
        asbm_density(np.array([0.0]), -1.0, 0.5)


# --- imsbm_density ---

def test_imsbm_density_normalization():
    """IMSBM density should integrate to 1."""
    for alpha_IM in [0.3, 0.5, 0.7]:
        x = np.linspace(-10, 10, 2000)
        p = imsbm_density(x, 1.0, alpha_IM)
        integral = np.trapz(p, x)
        assert abs(integral - 1.0) < 1e-3, f"alpha_IM={alpha_IM}: norm={integral}"


def test_imsbm_density_symmetric_at_half():
    """alpha_IM=0.5 should give symmetric N(0,t) distribution."""
    t = 1.0
    x = np.linspace(-5, 5, 500)
    p = imsbm_density(x, t, 0.5)
    gaussian = norm.pdf(x, loc=0, scale=np.sqrt(t))
    np.testing.assert_allclose(p, gaussian, rtol=1e-6)


def test_imsbm_density_nonnegative():
    """IMSBM density should be nonnegative."""
    x = np.linspace(-5, 5, 200)
    for alpha_IM in [0.2, 0.5, 0.8]:
        p = imsbm_density(x, 1.0, alpha_IM)
        assert np.all(p >= 0.0)


def test_imsbm_density_invalid():
    """Should raise ValueError for invalid alpha_IM."""
    with pytest.raises(ValueError):
        imsbm_density(np.array([0.0]), 1.0, 0.0)
    with pytest.raises(ValueError):
        imsbm_density(np.array([0.0]), 1.0, 1.0)


# --- sign probabilities ---

def test_asbm_sign_prob_at_zero():
    """At delta=0, P(X>0) = 0.5."""
    assert asbm_sign_probability(0.0) == pytest.approx(0.5, abs=1e-12)


def test_asbm_sign_prob_positive_delta():
    """For delta>0, P(X>0) > 0.5."""
    assert asbm_sign_probability(0.6) > 0.5


def test_asbm_sign_prob_negative_delta():
    """For delta<0, P(X>0) < 0.5."""
    assert asbm_sign_probability(-0.6) < 0.5


def test_asbm_sign_prob_range():
    """P(X>0) must be in (0,1) for all delta in (-1,1)."""
    for delta in [-0.9, -0.5, 0.0, 0.5, 0.9]:
        p = asbm_sign_probability(delta)
        assert 0.0 < p < 1.0, f"delta={delta}: P={p}"


def test_sign_prob_differs_from_alpha_IM():
    """ASBM sign prob differs from alpha_IM = (1+delta)/2 for delta != 0."""
    for delta in [-0.6, 0.6]:
        asbm_p = asbm_sign_probability(delta)
        alpha_IM = imsbm_sign_probability_from_delta(delta)
        # They should differ by a nonzero amount
        assert abs(asbm_p - alpha_IM) > 1e-4, (
            f"delta={delta}: ASBM P={asbm_p}, alpha_IM={alpha_IM}"
        )


def test_sign_prob_coincide_at_zero():
    """At delta=0, ASBM sign prob equals alpha_IM = 0.5."""
    assert asbm_sign_probability(0.0) == pytest.approx(
        imsbm_sign_probability_from_delta(0.0), abs=1e-12
    )


# --- density difference metrics ---

def test_l1_diff_zero_when_equal():
    """L1 diff should be 0 when both densities are the same."""
    x = np.linspace(-5, 5, 200)
    q = asbm_density(x, 1.0, 0.0)
    assert density_l1_difference(x, q, q) == pytest.approx(0.0, abs=1e-12)


def test_sup_norm_diff_nonzero_for_different_delta():
    """Sup-norm diff should be positive for delta != 0."""
    x = np.linspace(-5, 5, 500)
    q = asbm_density(x, 1.0, 0.6)
    p = imsbm_density(x, 1.0, 0.8)  # alpha_IM = (1+0.6)/2 = 0.8
    assert density_sup_norm_difference(q, p) > 0.01


def test_l1_diff_vanishes_at_delta_zero():
    """At delta=0, ASBM and IMSBM with alpha_IM=0.5 should be identical (same N(0,t))."""
    x = np.linspace(-8, 8, 2000)
    q = asbm_density(x, 1.0, 0.0)
    p = imsbm_density(x, 1.0, 0.5)
    l1 = density_l1_difference(x, q, p)
    assert l1 < 1e-4, f"L1 diff at delta=0: {l1}"


# --- Monte Carlo simulation ---

def test_simulate_asbm_mean():
    """ASBM samples should have mean approx 0 (by symmetry at delta~0)."""
    samples = simulate_asbm(0.0, 1.0, 20000, seed=42)
    assert abs(np.mean(samples)) < 0.05


def test_simulate_asbm_variance():
    """ASBM X_t^A = sqrt(1-d^2)*W1 + d*|W2|. 
    Var = (1-d^2)*t + d^2*(1-2/pi)*t = t*(1 - d^2*2/pi)."""
    delta = 0.6
    t = 1.0
    n = 100000
    samples = simulate_asbm(delta, t, n, seed=7)
    expected_var = t * (1.0 - delta**2 * 2.0 / np.pi)
    assert abs(np.var(samples) - expected_var) < 0.02, (
        f"Var={np.var(samples):.4f}, expected={expected_var:.4f}"
    )


def test_simulate_imsbm_sign_probability():
    """IMSBM samples should have fraction positive ≈ alpha_IM."""
    alpha_IM = 0.7
    samples = simulate_imsbm(alpha_IM, 1.0, 50000, seed=1)
    frac_pos = np.mean(samples > 0)
    assert abs(frac_pos - alpha_IM) < 0.02, f"frac_pos={frac_pos}, alpha_IM={alpha_IM}"

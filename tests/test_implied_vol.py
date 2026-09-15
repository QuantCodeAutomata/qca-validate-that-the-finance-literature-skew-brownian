"""
Tests for src/implied_vol.py — implied volatility inversion and surface properties.
"""
import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.implied_vol import (
    bs_call, implied_vol_brent, wing_limits, atm_skew_constant,
    compute_atm_skew_numerical
)
from src.pricing import call_price


# --- bs_call ---

def test_bs_call_atm():
    """ATM BS call at r=0, T=1, sigma=0.5 should be ≈ 19.95."""
    C = bs_call(100.0, 100.0, 1.0, 0.0, 0.5)
    assert 15.0 < C < 25.0


def test_bs_call_deep_itm():
    """Very deep ITM call ≈ S0 - K (intrinsic) plus small time value."""
    # K=10 is extreme ITM: intrinsic = 90, time value small
    C = bs_call(100.0, 10.0, 1.0, 0.0, 0.5)
    assert abs(C - 90.0) < 1.0


def test_bs_call_deep_otm():
    """Very deep OTM call ≈ 0."""
    C = bs_call(100.0, 300.0, 1.0, 0.0, 0.5)
    assert C < 1.0


# --- implied_vol_brent ---

def test_iv_roundtrip_at_multiple_sigma():
    """Invert BS call to recover original sigma."""
    S0 = 100.0
    T = 1.0
    r = 0.0
    for sigma in [0.1, 0.3, 0.5, 0.8]:
        for K in [90.0, 100.0, 110.0]:
            C = bs_call(S0, K, T, r, sigma)
            iv = implied_vol_brent(C, S0, K, T, r)
            if iv is not None:
                assert abs(iv - sigma) < 1e-4, (
                    f"sigma={sigma}, K={K}: recovered IV={iv}"
                )


def test_iv_returns_none_for_bad_price():
    """implied_vol_brent should return None for prices outside bounds."""
    S0 = 100.0
    K = 100.0
    T = 1.0
    # Price larger than S0 — impossible call value
    iv = implied_vol_brent(200.0, S0, K, T, 0.0)
    assert iv is None


def test_iv_returns_none_for_zero_price():
    """Very small price should return None."""
    iv = implied_vol_brent(1e-15, 100.0, 100.0, 1.0, 0.0)
    assert iv is None


# --- wing_limits ---

def test_wing_limits_at_zero_delta():
    """At delta=0, both wings equal sigma."""
    sigma = 0.5
    lo, hi = wing_limits(sigma, 0.0)
    assert lo == pytest.approx(sigma, rel=1e-10)
    assert hi == pytest.approx(sigma, rel=1e-10)


def test_wing_limits_negative_delta():
    """For delta < 0: lo_wing = sigma*sqrt(1-delta^2) < sigma = hi_wing."""
    sigma = 0.5
    delta = -0.6
    lo, hi = wing_limits(sigma, delta)
    assert lo == pytest.approx(sigma * np.sqrt(1.0 - delta**2), rel=1e-10)
    assert hi == pytest.approx(sigma, rel=1e-10)
    assert lo < hi


def test_wing_limits_positive_delta():
    """For delta > 0: same formula applies but side assignment flips."""
    sigma = 0.5
    delta = 0.6
    lo, hi = wing_limits(sigma, delta)
    assert lo < hi


# --- atm_skew_constant ---

def test_atm_skew_constant_at_zero_delta():
    """At delta=0, skew constant should be 0 (flat surface)."""
    const = atm_skew_constant(0.5, 0.0)
    assert abs(const) < 1e-6


def test_atm_skew_constant_negative_delta_negative():
    """For delta < 0, skew constant should be negative (downward skew)."""
    const = atm_skew_constant(0.5, -0.6)
    assert const < 0.0, f"Expected negative skew constant, got {const}"


def test_atm_skew_constant_positive_delta_positive():
    """For delta > 0, skew constant should be positive."""
    const = atm_skew_constant(0.5, 0.6)
    assert const > 0.0


# --- flat surface at delta=0 ---

def test_flat_iv_surface_at_delta_zero():
    """IV should be approximately flat at sigma when delta=0."""
    S0 = 100.0
    sigma = 0.5
    r = 0.0
    T = 1.0
    kappa_vals = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    K_vals = S0 * np.exp(kappa_vals)
    for K in K_vals:
        C = call_price(S0, K, T, r, sigma, 0.0)
        iv = implied_vol_brent(C, S0, K, T, r)
        if iv is not None:
            assert abs(iv - sigma) < 0.01, f"IV={iv} for K={K}, expected sigma={sigma}"

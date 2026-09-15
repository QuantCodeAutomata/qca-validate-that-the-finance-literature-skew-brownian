"""
Tests for src/pricing.py — skew-normal European option pricing.
"""
import numpy as np
import pytest
from scipy.stats import norm

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pricing import (
    alpha_sn_from_delta, mu_star, b_plus, b_minus,
    phi_skewnorm, extended_skewnorm_pdf, extended_skewnorm_cdf_quad,
    call_price, put_price, call_price_integration, black_scholes_call
)


# --- mu_star ---

def test_mu_star_at_delta_zero():
    """At delta=0, mu*(T,sigma,0) = sigma^2*T/2 + log(2*Phi(0)) = sigma^2*T/2 (since Phi(0)=0.5)."""
    T = 1.0
    sigma = 0.5
    expected = 0.5 * sigma**2 * T + np.log(2.0 * norm.cdf(0.0))
    result = mu_star(T, sigma, 0.0)
    assert result == pytest.approx(expected, rel=1e-10)


def test_mu_star_positive_T():
    """mu_star should be real-valued for all valid parameters."""
    for delta in [-0.6, 0.0, 0.6]:
        for T in [0.1, 1.0, 2.0]:
            val = mu_star(T, 0.5, delta)
            assert np.isfinite(val), f"mu_star not finite for delta={delta}, T={T}"


# --- phi_skewnorm ---

def test_phi_skewnorm_at_zero_alpha():
    """phi(x; 0) = 2*phi(x)*0.5 = phi(x) (standard Gaussian)."""
    x = np.linspace(-3, 3, 50)
    result = phi_skewnorm(x, 0.0)
    expected = norm.pdf(x)
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_phi_skewnorm_normalization():
    """phi(x; alpha) integrates to 1."""
    from scipy.integrate import quad
    for alpha in [-2.0, 0.0, 2.0]:
        val, _ = quad(lambda x: phi_skewnorm(x, alpha), -15, 15, limit=200)
        assert abs(val - 1.0) < 1e-5, f"alpha={alpha}: norm={val}"


def test_phi_skewnorm_nonnegative():
    """phi(x; alpha) >= 0 everywhere."""
    x = np.linspace(-5, 5, 100)
    for alpha in [-3.0, 0.0, 3.0]:
        result = phi_skewnorm(x, alpha)
        assert np.all(result >= 0.0)


# --- extended skewnorm PDF ---

def test_extended_skewnorm_pdf_tau_zero_reduces():
    """phi(x; alpha, 0) = phi(x)*Phi(0*sqrt(1+alpha^2)+alpha*x)/Phi(0) = phi(x)*Phi(alpha*x)/0.5 = 2*phi(x)*Phi(alpha*x)."""
    x_vals = np.array([-2.0, 0.0, 1.5])
    for x in x_vals:
        alpha = 1.5
        result = extended_skewnorm_pdf(x, alpha, 0.0)
        expected = 2.0 * norm.pdf(x) * norm.cdf(alpha * x)
        assert result == pytest.approx(expected, rel=1e-6), f"x={x}"


# --- call_price ---

def test_call_price_black_scholes_recovery():
    """At delta=0, call_price should equal Black-Scholes."""
    S0 = 100.0
    sigma = 0.5
    r = 0.0
    for T in [0.1, 0.5, 1.0]:
        for kappa in [-0.5, 0.0, 0.5]:
            K = S0 * np.exp(kappa)
            C_sn = call_price(S0, K, T, r, sigma, 0.0)
            C_bs = black_scholes_call(S0, K, T, r, sigma)
            assert abs(C_sn - C_bs) < 1e-3, (
                f"BS recovery failed: T={T}, kappa={kappa}, C_sn={C_sn}, C_bs={C_bs}"
            )


def test_call_price_nonnegative():
    """Call price must be >= 0."""
    S0 = 100.0
    sigma = 0.5
    r = 0.0
    for delta in [-0.6, 0.0, 0.6]:
        for T in [0.1, 1.0]:
            K_arr = np.array([80.0, 100.0, 120.0])
            C = call_price(S0, K_arr, T, r, sigma, delta)
            assert np.all(np.asarray(C) >= 0.0), f"Negative call: delta={delta}, T={T}"


def test_call_price_lower_bound():
    """Call price >= max(S0 - K*exp(-rT), 0)."""
    S0 = 100.0
    sigma = 0.5
    r = 0.01
    T = 1.0
    for delta in [-0.6, 0.0, 0.6]:
        K_arr = np.array([80.0, 100.0, 120.0])
        C = np.asarray(call_price(S0, K_arr, T, r, sigma, delta))
        lower = np.maximum(S0 - K_arr * np.exp(-r * T), 0.0)
        assert np.all(C >= lower - 1e-8), f"Lower bound violated: delta={delta}"


def test_call_price_decreasing_in_K():
    """Call price should be nonincreasing in strike K."""
    S0 = 100.0
    sigma = 0.5
    r = 0.0
    T = 1.0
    for delta in [-0.6, 0.0, 0.6]:
        K_arr = np.linspace(80, 130, 20)
        C = np.asarray(call_price(S0, K_arr, T, r, sigma, delta))
        diffs = np.diff(C)
        assert np.all(diffs <= 1e-6), f"Call not decreasing in K: delta={delta}, max diff={np.max(diffs)}"


def test_put_call_parity():
    """C - P = S0 - K*exp(-rT)."""
    S0 = 100.0
    sigma = 0.5
    r = 0.0
    for delta in [-0.6, 0.0, 0.6]:
        for T in [0.5, 1.0]:
            K_arr = np.array([90.0, 100.0, 110.0])
            C = np.asarray(call_price(S0, K_arr, T, r, sigma, delta))
            P = np.asarray(put_price(S0, K_arr, T, r, sigma, delta))
            parity = C - P
            expected = S0 - K_arr * np.exp(-r * T)
            np.testing.assert_allclose(parity, expected, atol=1e-4,
                                        err_msg=f"Parity failed: delta={delta}, T={T}")


def test_call_price_vs_integration():
    """Analytical price should be close to numerical integration."""
    S0 = 100.0
    sigma = 0.5
    r = 0.0
    for delta in [-0.6, 0.6]:
        for kappa in [-0.5, 0.0, 0.5]:
            K = S0 * np.exp(kappa)
            C_formula = call_price(S0, K, 1.0, r, sigma, delta)
            C_integral = call_price_integration(S0, K, 1.0, r, sigma, delta)
            rel_err = abs(C_formula - C_integral) / max(abs(C_integral), 1e-6)
            assert rel_err < 0.05, (
                f"Integration mismatch: delta={delta}, kappa={kappa}, "
                f"formula={C_formula:.4f}, integral={C_integral:.4f}, rel_err={rel_err:.4f}"
            )


# --- b_plus / b_minus ---

def test_b_minus_greater_than_b_plus():
    """b_- = b_+ + y > b_+ always (since y > 0)."""
    y = 0.5 * np.sqrt(1.0)
    rho = 0.0
    delta = -0.3
    for kappa in [-1.0, 0.0, 1.0]:
        bp = b_plus(kappa, y, delta, rho)
        bm = b_minus(kappa, y, delta, rho)
        assert bm > bp, f"b_minus should exceed b_plus: kappa={kappa}"


# --- black_scholes_call ---

def test_bs_call_known_values():
    """BS call: ATM, r=0, T=1, sigma=0.5 should give approx 19.95."""
    C = black_scholes_call(100.0, 100.0, 1.0, 0.0, 0.5)
    # Standard result: ~19.95
    assert 15.0 < C < 25.0, f"Unexpected BS ATM price: {C}"


def test_bs_call_deep_itm():
    """Very deep ITM call (K << S0) should be close to S0 - K*exp(-rT)."""
    S0 = 100.0
    K = 10.0
    C = black_scholes_call(S0, K, 1.0, 0.0, 0.5)
    assert abs(C - (S0 - K)) < 0.5

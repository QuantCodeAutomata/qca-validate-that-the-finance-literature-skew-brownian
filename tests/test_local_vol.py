"""
Tests for src/local_vol.py — SNLV local half-variance.
"""
import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.local_vol import (
    alpha_sn_from_delta, b_plus_lv, extended_skewnorm_cdf_scalar,
    Delta_func, R_func, local_half_variance, local_half_variance_t0_extension
)


def test_alpha_sn_zero():
    assert alpha_sn_from_delta(0.0) == pytest.approx(0.0, abs=1e-12)


def test_alpha_sn_invalid():
    with pytest.raises(ValueError):
        alpha_sn_from_delta(1.0)


def test_b_plus_lv_formula():
    """Verify b_plus computation against manual calculation."""
    kappa = 0.1
    y = 0.5
    delta = -0.3
    from scipy.stats import norm
    log_norm = np.log(2.0 * norm.cdf(delta * y))
    expected = (kappa + log_norm - 0.0 - 0.5 * y**2) / y
    result = b_plus_lv(kappa, y, delta, 0.0)
    assert result == pytest.approx(expected, rel=1e-10)


def test_extended_cdf_bounds():
    """Extended skewnorm CDF should be in [0, 1]."""
    for x in [-3.0, -1.0, 0.0, 1.0, 3.0]:
        for alpha in [-2.0, 0.0, 2.0]:
            for tau in [-1.0, 0.0, 1.0]:
                val = extended_skewnorm_cdf_scalar(x, alpha, tau)
                assert 0.0 <= val <= 1.0 + 1e-6, (
                    f"CDF out of bounds: x={x}, alpha={alpha}, tau={tau}, val={val}"
                )


def test_extended_cdf_monotone():
    """Extended skewnorm CDF should be nondecreasing in x."""
    alpha = 1.0
    tau = 0.5
    x_vals = np.linspace(-3.0, 3.0, 10)
    cdf_vals = [extended_skewnorm_cdf_scalar(x, alpha, tau) for x in x_vals]
    diffs = np.diff(cdf_vals)
    assert np.all(diffs >= -1e-6), "CDF not monotone"


def test_local_half_variance_bounds():
    """v_L should be in [sigma^2/2*(1-delta^2), sigma^2/2]."""
    sigma = 0.5
    for delta in [-0.6, 0.0, 0.6]:
        lo = 0.5 * sigma**2 * (1.0 - delta**2)
        hi = 0.5 * sigma**2
        kappa_grid = np.linspace(-2, 2, 20)
        for T in [0.1, 1.0]:
            vL = local_half_variance(kappa_grid, T, sigma, delta)
            vL_arr = np.asarray(vL)
            assert np.all(vL_arr >= lo - 1e-9), (
                f"Lower bound violated: delta={delta}, T={T}, min={np.min(vL_arr)}"
            )
            assert np.all(vL_arr <= hi + 1e-9), (
                f"Upper bound violated: delta={delta}, T={T}, max={np.max(vL_arr)}"
            )


def test_local_half_variance_at_zero_delta():
    """At delta=0, v_L = sigma^2/2 everywhere."""
    sigma = 0.5
    delta = 0.0
    kappa_grid = np.linspace(-2, 2, 20)
    vL = local_half_variance(kappa_grid, 1.0, sigma, delta)
    expected = 0.5 * sigma**2
    np.testing.assert_allclose(np.asarray(vL), expected, rtol=1e-4)


def test_local_half_variance_t0_bounds():
    """t=0 extension should also be within theoretical bounds."""
    sigma = 0.5
    for delta in [-0.6, 0.6]:
        lo = 0.5 * sigma**2 * (1.0 - delta**2)
        hi = 0.5 * sigma**2
        kappa_grid = np.linspace(-2, 2, 20)
        vL0 = local_half_variance_t0_extension(kappa_grid, sigma, delta)
        vL0_arr = np.asarray(vL0)
        assert np.all(vL0_arr >= lo - 1e-9)
        assert np.all(vL0_arr <= hi + 1e-9)


def test_local_half_variance_invalid_t():
    """Should raise ValueError for t <= 0."""
    with pytest.raises(ValueError):
        local_half_variance(0.0, 0.0, 0.5, 0.3)


def test_local_half_variance_scalar_input():
    """Should handle scalar kappa input."""
    vL = local_half_variance(0.0, 1.0, 0.5, -0.6)
    assert isinstance(vL, float)

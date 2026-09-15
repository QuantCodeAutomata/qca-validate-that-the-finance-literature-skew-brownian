"""
Azzalini Skew Brownian Motion (ASBM) vs Ito-McKean Skew Brownian Motion (IMSBM).

This module implements density functions and comparison utilities for ASBM and IMSBM.

ABSM: X_t^A = sqrt(1 - delta^2) * W1_t + delta * |W2_t|
IMSBM: piecewise density with excursion parameter alpha_IM
"""
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
from typing import Union

# phi and Phi from scipy - Context7 confirmed scipy.stats.norm
phi = norm.pdf   # standard normal PDF
Phi = norm.cdf   # standard normal CDF


def alpha_sn_from_delta(delta: float) -> float:
    """Compute skew-normal shape parameter alpha_SN = delta / sqrt(1 - delta^2).
    
    Args:
        delta: Skew parameter in (-1, 1).
    
    Returns:
        alpha_SN: Skew-normal shape parameter.
    """
    if abs(delta) >= 1.0:
        raise ValueError(f"delta must be in (-1, 1), got {delta}")
    return delta / np.sqrt(1.0 - delta**2)


def asbm_density(x: np.ndarray, t: float, delta: float) -> np.ndarray:
    """Analytical marginal density of ASBM at time t.
    
    Skew-normal marginal:
        q_t(x) = (2 / sqrt(t)) * phi(x/sqrt(t)) * Phi(alpha_SN * x / sqrt(t))
    
    where alpha_SN = delta / sqrt(1 - delta^2).
    
    Args:
        x: Evaluation grid (array).
        t: Time (t > 0).
        delta: Skew parameter in (-1, 1).
    
    Returns:
        Density values at x.
    """
    if t <= 0:
        raise ValueError(f"t must be > 0, got {t}")
    alpha_SN = alpha_sn_from_delta(delta)
    sqrt_t = np.sqrt(t)
    # q_t(x) = (2/sqrt(t)) * phi(x/sqrt(t)) * Phi(alpha_SN * x/sqrt(t))
    return (2.0 / sqrt_t) * phi(x / sqrt_t) * Phi(alpha_SN * x / sqrt_t)


def imsbm_density(x: np.ndarray, t: float, alpha_IM: float) -> np.ndarray:
    """Analytical marginal density of IMSBM at time t.
    
    Two-piece Gaussian (half-normal mixture):
        p_t(x) = alpha_IM * (2/sqrt(2*pi*t)) * exp(-x^2/(2t))  for x > 0
                 (1-alpha_IM) * (2/sqrt(2*pi*t)) * exp(-x^2/(2t))  for x < 0
    
    Note: at x=0 the density is the average (continuity by convention).
    
    Args:
        x: Evaluation grid (array).
        t: Time (t > 0).
        alpha_IM: Excursion probability parameter in (0, 1).
    
    Returns:
        Density values at x.
    """
    if t <= 0:
        raise ValueError(f"t must be > 0, got {t}")
    if not (0 < alpha_IM < 1):
        raise ValueError(f"alpha_IM must be in (0,1), got {alpha_IM}")
    sqrt_t = np.sqrt(t)
    half_normal_factor = 2.0 / (np.sqrt(2.0 * np.pi * t))
    base = half_normal_factor * np.exp(-x**2 / (2.0 * t))
    result = np.where(x > 0, alpha_IM * base,
                      np.where(x < 0, (1.0 - alpha_IM) * base,
                               0.5 * (alpha_IM + (1.0 - alpha_IM)) * base))
    return result


def asbm_sign_probability(delta: float) -> float:
    """Compute P(X_t^A > 0) for ASBM.
    
    Formula: P(X_t^A > 0) = 1/2 + (1/pi) * arctan(delta / sqrt(1 - delta^2))
                          = 1/2 + (1/pi) * arctan(alpha_SN)
    
    Args:
        delta: Skew parameter in (-1, 1).
    
    Returns:
        Probability that ASBM is positive.
    """
    alpha_SN = alpha_sn_from_delta(delta)
    return 0.5 + (1.0 / np.pi) * np.arctan(alpha_SN)


def imsbm_sign_probability_from_delta(delta: float) -> float:
    """Get IMSBM sign probability alpha_IM from the erroneous literature mapping delta = 2*alpha_IM - 1.
    
    The mistaken identification: alpha_IM = (1 + delta) / 2.
    
    Args:
        delta: Skew parameter.
    
    Returns:
        alpha_IM under the mistaken mapping.
    """
    return (1.0 + delta) / 2.0


def density_l1_difference(x: np.ndarray, q: np.ndarray, p: np.ndarray) -> float:
    """Compute L1 norm difference between two densities on grid x.
    
    Args:
        x: Evaluation grid.
        q: ASBM density values.
        p: IMSBM density values.
    
    Returns:
        L1 difference (trapezoidal integration).
    """
    return float(np.trapz(np.abs(q - p), x))


def density_sup_norm_difference(q: np.ndarray, p: np.ndarray) -> float:
    """Compute sup-norm difference between two density arrays.
    
    Args:
        q: ASBM density values.
        p: IMSBM density values.
    
    Returns:
        Supremum norm of the difference.
    """
    return float(np.max(np.abs(q - p)))


def simulate_asbm(delta: float, t: float, n_samples: int, seed: int = 42) -> np.ndarray:
    """Simulate ASBM marginal X_t^A = sqrt(1-delta^2)*W1_t + delta*|W2_t|.
    
    W1_t, W2_t ~ N(0, t) independently.
    
    Args:
        delta: Skew parameter in (-1, 1).
        t: Time horizon.
        n_samples: Number of Monte Carlo samples.
        seed: Random seed for reproducibility.
    
    Returns:
        Array of ASBM samples.
    """
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, np.sqrt(t), size=n_samples)
    W2 = rng.normal(0.0, np.sqrt(t), size=n_samples)
    return np.sqrt(1.0 - delta**2) * W1 + delta * np.abs(W2)


def simulate_imsbm(alpha_IM: float, t: float, n_samples: int, seed: int = 43) -> np.ndarray:
    """Simulate IMSBM marginal by piecewise density sampling.
    
    Draw |N(0,t)| and assign sign positive with prob alpha_IM, negative otherwise.
    
    Args:
        alpha_IM: Excursion probability in (0,1).
        t: Time horizon.
        n_samples: Number of Monte Carlo samples.
        seed: Random seed.
    
    Returns:
        Array of IMSBM samples.
    """
    rng = np.random.default_rng(seed)
    magnitudes = np.abs(rng.normal(0.0, np.sqrt(t), size=n_samples))
    signs = np.where(rng.uniform(size=n_samples) < alpha_IM, 1.0, -1.0)
    return signs * magnitudes

"""
Zhu-He mispricing: incorrect sign handling of skew parameter delta.

The error: replacing delta with |delta| in the sign-sensitive terms
(alpha_SN and/or the martingale normalization log(2*Phi(delta*sigma*sqrt(T)))).

For delta >= 0: correct and incorrect formulas coincide.
For delta < 0: material mispricing arises from the sign erasure.
"""
import numpy as np
from scipy.stats import norm, skewnorm
from scipy.integrate import quad
from typing import Union

phi = norm.pdf
Phi = norm.cdf


def alpha_sn_from_delta(delta: float) -> float:
    """Compute alpha_SN = delta / sqrt(1 - delta^2)."""
    if abs(delta) >= 1.0:
        raise ValueError(f"delta must be in (-1, 1), got {delta}")
    return delta / np.sqrt(1.0 - delta**2)


def extended_skewnorm_cdf_scalar(x: float, alpha: float, tau: float) -> float:
    """Extended skew-normal CDF via numerical integration."""
    def integrand(u: float) -> float:
        return Phi(np.sqrt(1.0 + alpha**2) * x - alpha * u) * phi(u)
    upper = max(15.0, abs(tau) + 15.0)
    val, _ = quad(integrand, -tau, upper, limit=200)
    denom = Phi(tau)
    if denom < 1e-300:
        return 0.0
    return val / denom


def extended_skewnorm_cdf_vec(x: np.ndarray, alpha: float, tau: float) -> np.ndarray:
    """Vectorized extended skew-normal CDF."""
    return np.array([extended_skewnorm_cdf_scalar(float(xi), alpha, tau) for xi in np.atleast_1d(x)])


def correct_call_price(
    S0: float,
    K: Union[float, np.ndarray],
    T: float,
    r: float,
    sigma: float,
    delta: float
) -> Union[float, np.ndarray]:
    """Correct skew-normal European call price with signed delta.
    
    C = S0*[1 - Phi(b_+; alpha_SN, delta*sigma*sqrt(T))] - K*exp(-rT)*[1 - Phi(b_-; alpha_SN)]
    
    Uses signed delta in alpha_SN and in log(2*Phi(delta*sigma*sqrt(T))).
    """
    K_arr = np.atleast_1d(np.asarray(K, dtype=float))
    scalar = np.isscalar(K)
    
    alpha_SN = alpha_sn_from_delta(delta)
    y = sigma * np.sqrt(T)
    rho = r * T
    tau = delta * y  # signed tau
    
    kappa_arr = np.log(K_arr / S0)
    log_norm = np.log(2.0 * Phi(delta * y))  # signed delta here
    
    bp = (kappa_arr + log_norm - rho - 0.5 * y**2) / y
    bm = (kappa_arr + log_norm - rho + 0.5 * y**2) / y
    
    # Phi(b_-; alpha_SN) = one-param skewnorm CDF
    Phi_bm = skewnorm.cdf(bm, a=alpha_SN)
    # Phi(b_+; alpha_SN, tau) = extended skewnorm CDF
    Phi_bp_ext = extended_skewnorm_cdf_vec(bp, alpha_SN, tau)
    
    C = S0 * (1.0 - Phi_bp_ext) - K_arr * np.exp(-rho) * (1.0 - Phi_bm)
    C = np.maximum(C, np.maximum(S0 - K_arr * np.exp(-rho), 0.0))
    
    return float(C[0]) if scalar else C


def incorrect_call_price(
    S0: float,
    K: Union[float, np.ndarray],
    T: float,
    r: float,
    sigma: float,
    delta: float
) -> Union[float, np.ndarray]:
    """Incorrect Zhu-He call price: replaces delta with |delta| in sign-sensitive terms.
    
    This is the erroneous formula that uses |delta| instead of delta in:
      - alpha_SN = |delta| / sqrt(1 - delta^2) [positive always]
      - tau = |delta| * sigma * sqrt(T) [positive always]
      - log(2*Phi(|delta|*sigma*sqrt(T))) [always positive contribution]
    
    For delta >= 0: coincides with correct formula.
    For delta < 0: generates material mispricing.
    """
    K_arr = np.atleast_1d(np.asarray(K, dtype=float))
    scalar = np.isscalar(K)
    
    abs_delta = abs(delta)  # Key sign error: always use |delta|
    alpha_SN_wrong = abs_delta / np.sqrt(1.0 - delta**2)  # positive always
    y = sigma * np.sqrt(T)
    rho = r * T
    tau_wrong = abs_delta * y  # positive always
    
    kappa_arr = np.log(K_arr / S0)
    log_norm_wrong = np.log(2.0 * Phi(abs_delta * y))  # |delta| instead of delta
    
    bp_wrong = (kappa_arr + log_norm_wrong - rho - 0.5 * y**2) / y
    bm_wrong = (kappa_arr + log_norm_wrong - rho + 0.5 * y**2) / y
    
    Phi_bm_wrong = skewnorm.cdf(bm_wrong, a=alpha_SN_wrong)
    Phi_bp_ext_wrong = extended_skewnorm_cdf_vec(bp_wrong, alpha_SN_wrong, tau_wrong)
    
    C_wrong = S0 * (1.0 - Phi_bp_ext_wrong) - K_arr * np.exp(-rho) * (1.0 - Phi_bm_wrong)
    C_wrong = np.maximum(C_wrong, np.maximum(S0 - K_arr * np.exp(-rho), 0.0))
    
    return float(C_wrong[0]) if scalar else C_wrong


def compute_mispricing(
    S0: float,
    K_arr: np.ndarray,
    T: float,
    r: float,
    sigma: float,
    delta: float
) -> dict:
    """Compute mispricing diagnostics between correct and incorrect formulas.
    
    Args:
        S0: Initial asset price.
        K_arr: Strike grid.
        T: Maturity.
        r: Risk-free rate.
        sigma: Volatility.
        delta: Skew parameter.
    
    Returns:
        Dictionary with price arrays and error metrics.
    """
    C_correct = correct_call_price(S0, K_arr, T, r, sigma, delta)
    C_wrong = incorrect_call_price(S0, K_arr, T, r, sigma, delta)
    
    abs_error = np.abs(C_correct - C_wrong)
    # Relative error vs correct price
    safe_denom = np.where(C_correct > 1e-8, C_correct, np.nan)
    rel_error = abs_error / safe_denom
    # Basis point error normalized by S0
    bp_error = 10000.0 * abs_error / S0
    
    return {
        'K': K_arr,
        'C_correct': C_correct,
        'C_wrong': C_wrong,
        'abs_error': abs_error,
        'rel_error': rel_error,
        'bp_error': bp_error,
        'max_abs_error': float(np.max(abs_error)),
        'mean_abs_error': float(np.mean(abs_error)),
        'max_rel_error': float(np.nanmax(rel_error)),
    }

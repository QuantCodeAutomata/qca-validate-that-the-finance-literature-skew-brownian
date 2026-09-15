"""
Implied Volatility Surface for the Skew-Normal Model.

Inverts Black-Scholes prices to compute sigma_BS(T, kappa) and
analyzes ATM level, skew, and wing asymptotics.
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from typing import Union, Optional, Tuple
import warnings

phi = norm.pdf
Phi = norm.cdf


def bs_call(
    S0: float,
    K: Union[float, np.ndarray],
    T: float,
    r: float,
    sigma: float
) -> Union[float, np.ndarray]:
    """Black-Scholes call price."""
    K_arr = np.atleast_1d(np.asarray(K, dtype=float))
    scalar = np.isscalar(K)
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S0 / K_arr) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    C = S0 * Phi(d1) - K_arr * np.exp(-r * T) * Phi(d2)
    return float(C[0]) if scalar else C


def implied_vol_brent(
    C_market: float,
    S0: float,
    K: float,
    T: float,
    r: float,
    tol: float = 1e-9,
    sigma_lo: float = 1e-6,
    sigma_hi: float = 10.0
) -> Optional[float]:
    """Invert Black-Scholes to get implied volatility via Brent's method.
    
    Args:
        C_market: Market call price.
        S0: Initial asset price.
        K: Strike.
        T: Maturity.
        r: Risk-free rate.
        tol: Tolerance for root finding.
        sigma_lo: Lower bound for sigma search.
        sigma_hi: Upper bound for sigma search.
    
    Returns:
        Implied volatility or None if inversion fails.
    """
    # Check intrinsic value bounds
    intrinsic = max(S0 * np.exp(0.0) - K * np.exp(-r * T), 0.0)
    if C_market < intrinsic - 1e-8:
        return None
    if C_market > S0 + 1e-8:
        return None
    if C_market < 1e-12:
        return None
    
    try:
        def objective(sigma: float) -> float:
            return bs_call(S0, K, T, r, sigma) - C_market
        
        iv = brentq(objective, sigma_lo, sigma_hi, xtol=tol, maxiter=200)
        return float(iv)
    except (ValueError, RuntimeError):
        return None


def compute_iv_surface(
    S0: float,
    kappa_grid: np.ndarray,
    T_grid: np.ndarray,
    r: float,
    sigma: float,
    delta: float,
    call_price_fn
) -> np.ndarray:
    """Compute Black-Scholes implied volatility surface.
    
    Args:
        S0: Initial asset price.
        kappa_grid: Log moneyness grid (kappa = log(K/S0)).
        T_grid: Maturity grid.
        r: Risk-free rate.
        sigma: Model vol parameter.
        delta: Skew parameter.
        call_price_fn: Function(S0, K, T, r, sigma, delta) -> call price.
    
    Returns:
        IV surface, shape (len(T_grid), len(kappa_grid)), NaN where inversion fails.
    """
    n_T = len(T_grid)
    n_K = len(kappa_grid)
    iv_surface = np.full((n_T, n_K), np.nan)
    
    K_grid = S0 * np.exp(kappa_grid)
    
    for i, T in enumerate(T_grid):
        C_model = np.array([call_price_fn(S0, K, T, r, sigma, delta) for K in K_grid])
        for j, (K, C) in enumerate(zip(K_grid, C_model)):
            iv = implied_vol_brent(float(C), S0, float(K), float(T), r)
            iv_surface[i, j] = iv if iv is not None else np.nan
    
    return iv_surface


def atm_implied_vol_limit(sigma: float, delta: float) -> float:
    """Theoretical ATM implied vol limit as T -> 0.
    
    From the paper: sigma_BS(T, 0) -> sigma * sqrt(2*pi) * [phi_SN(d_star; alpha_SN) - ...]
    where d_star = delta * sqrt(2/pi) and alpha_SN = delta/sqrt(1-delta^2).
    
    Custom - Context7 found no library equivalent (paper asymptotic result).
    
    Args:
        sigma: Volatility parameter.
        delta: Skew parameter.
    
    Returns:
        Theoretical ATM IV limit.
    """
    alpha_SN = delta / np.sqrt(1.0 - delta**2) if abs(delta) < 1.0 else np.sign(delta) * 1e9
    d_star = delta * np.sqrt(2.0 / np.pi)
    
    # phi_SN(d_star; alpha_SN) = 2 * phi(d_star) * Phi(alpha_SN * d_star)
    phi_sn_d = 2.0 * phi(d_star) * Phi(alpha_SN * d_star)
    
    # Delta(d_star, alpha_SN, 0): with tau=0, Phi(tau)=0.5
    # Delta(x, alpha, 0) = Phi(x*sqrt(1+alpha^2)) - Phi(x; alpha, 0)
    # Phi(x; alpha, 0) = 2 * int_{0}^{inf} Phi(sqrt(1+alpha^2)*x - alpha*u) phi(u) du
    # Using formula: for tau=0, Phi(x; alpha, 0) = Phi(x) by symmetry if alpha=0, else use quad
    from scipy.integrate import quad
    def integrand_delta(u: float) -> float:
        return Phi(np.sqrt(1.0 + alpha_SN**2) * d_star - alpha_SN * u) * phi(u)
    
    # Phi(d_star; alpha_SN, 0) = (1/Phi(0)) * int_{0}^{inf} integrand du = 2 * int_0^inf ...
    val_cdf, _ = quad(integrand_delta, 0.0, 30.0, limit=200)
    Phi_ext_d = val_cdf / 0.5  # since Phi(0)=0.5
    
    Delta_d = Phi(d_star * np.sqrt(1.0 + alpha_SN**2)) - Phi_ext_d
    
    # phi(tau)/Phi(tau) at tau=0: phi(0)/Phi(0) = sqrt(2/pi) / 0.5 = 2*sqrt(2/pi)
    mills_at_0 = phi(0.0) / Phi(0.0)  # = sqrt(2/pi) / 0.5 = 2/sqrt(2*pi) * 2 = 2*sqrt(2/pi)
    
    # R(d_star, alpha_SN, 0)
    R_d = mills_at_0 * Delta_d / phi_sn_d if abs(phi_sn_d) > 1e-20 else 0.0
    
    # ATM IV limit
    limit_val = sigma * np.sqrt(2.0 * np.pi) * phi_sn_d * (1.0 - delta * R_d)
    return float(limit_val)


def atm_skew_constant(sigma: float, delta: float) -> float:
    """Theoretical scaled ATM skew constant: sqrt(T)*S(T,0) -> const as T->0.
    
    From paper: sqrt(2*pi) * [-1/2 + Phi(delta*sqrt(2/pi); alpha_SN)]
    
    where Phi(x; alpha_SN) = skewnorm CDF at x with shape alpha_SN.
    
    Custom - Context7 found no library equivalent.
    """
    from scipy.stats import skewnorm
    alpha_SN = delta / np.sqrt(1.0 - delta**2) if abs(delta) < 1.0 else np.sign(delta) * 1e9
    d_star = delta * np.sqrt(2.0 / np.pi)
    # Phi_SN(d_star; alpha_SN) = skewnorm.cdf(d_star, a=alpha_SN)
    Phi_sn_d = skewnorm.cdf(d_star, a=alpha_SN)
    return float(np.sqrt(2.0 * np.pi) * (-0.5 + Phi_sn_d))


def compute_atm_skew_numerical(
    T: float,
    S0: float,
    r: float,
    sigma: float,
    delta: float,
    call_price_fn,
    dkappa: Optional[float] = None
) -> Optional[float]:
    """Estimate ATM skew S(T,0) = d(sigma_BS)/d(kappa) at kappa=0 via central difference.
    
    Args:
        T: Maturity.
        S0: Initial price.
        r: Risk-free rate.
        sigma: Model parameter.
        delta: Skew parameter.
        call_price_fn: Pricing function.
        dkappa: Finite difference step (default linked to sqrt(T)).
    
    Returns:
        ATM skew estimate or None if inversion fails.
    """
    if dkappa is None:
        dkappa = max(0.02 * np.sqrt(T), 0.005)
    
    kappa_vals = np.array([-dkappa, dkappa])
    K_vals = S0 * np.exp(kappa_vals)
    C_vals = np.array([call_price_fn(S0, K, T, r, sigma, delta) for K in K_vals])
    
    iv_vals = []
    for K, C in zip(K_vals, C_vals):
        iv = implied_vol_brent(float(C), S0, float(K), float(T), r)
        if iv is None:
            return None
        iv_vals.append(iv)
    
    return (iv_vals[1] - iv_vals[0]) / (2.0 * dkappa)


def wing_limits(sigma: float, delta: float) -> Tuple[float, float]:
    """Return theoretical wing IV limits.
    
    For kappa*delta < 0: sigma_BS -> sigma * sqrt(1 - delta^2)
    For kappa*delta > 0: sigma_BS -> sigma
    
    Args:
        sigma: Volatility parameter.
        delta: Skew parameter.
    
    Returns:
        (left_wing_limit, right_wing_limit) depending on sign of delta.
    """
    lower_wing = sigma * np.sqrt(1.0 - delta**2)  # when kappa*delta < 0
    upper_wing = sigma  # when kappa*delta > 0
    return float(lower_wing), float(upper_wing)

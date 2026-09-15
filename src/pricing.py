"""
Closed-form European option pricing under skew-normal risk-neutral marginals.

Log-return X_T ~ SN distribution with:
  alpha_SN = delta/sqrt(1-delta^2)
  mu*(T,sigma,delta) = sigma^2*T/2 + log(2*Phi(delta*sigma*sqrt(T)))

Call price:
  C = S0 * [1 - Phi(b_+; alpha_SN, delta*sigma*sqrt(T))] - K*exp(-rT)*[1 - Phi(b_-; alpha_SN)]

Put price:
  P = K*exp(-rT)*Phi(b_-; alpha_SN) - S0*Phi(b_+; alpha_SN, delta*sigma*sqrt(T))
"""
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
from typing import Union

# Using scipy.stats.norm for phi and Phi - Context7 confirmed
phi = norm.pdf
Phi = norm.cdf


def alpha_sn_from_delta(delta: float) -> float:
    """Compute skew-normal shape parameter alpha_SN = delta / sqrt(1 - delta^2)."""
    if abs(delta) >= 1.0:
        raise ValueError(f"delta must be in (-1, 1), got {delta}")
    return delta / np.sqrt(1.0 - delta**2)


def mu_star(T: float, sigma: float, delta: float) -> float:
    """Compute martingale normalization constant mu*(T,sigma,delta).
    
    mu*(T,sigma,delta) = sigma^2*T/2 + log(2*Phi(delta*sigma*sqrt(T)))
    
    This ensures E[exp(X_T)] = 1 under the risk-neutral measure.
    
    Args:
        T: Maturity.
        sigma: Volatility scale.
        delta: Skew parameter.
    
    Returns:
        Martingale correction term.
    """
    return 0.5 * sigma**2 * T + np.log(2.0 * Phi(delta * sigma * np.sqrt(T)))


def b_plus(kappa: Union[float, np.ndarray], y: float, d: float, rho: float) -> Union[float, np.ndarray]:
    """Compute b_+ coefficient.
    
    b_+(kappa, y, d, rho) = [kappa + log(2*Phi(d*y)) - rho - y^2/2] / y
    
    where kappa = log(K/S0), y = sigma*sqrt(T), d = delta, rho = r*T.
    
    Args:
        kappa: Log moneyness log(K/S0).
        y: sigma * sqrt(T).
        d: delta.
        rho: r * T.
    
    Returns:
        b_+ value.
    """
    return (kappa + np.log(2.0 * Phi(d * y)) - rho - 0.5 * y**2) / y


def b_minus(kappa: Union[float, np.ndarray], y: float, d: float, rho: float) -> Union[float, np.ndarray]:
    """Compute b_- coefficient.
    
    b_-(kappa, y, d, rho) = [kappa + log(2*Phi(d*y)) - rho + y^2/2] / y
    
    Args:
        kappa: Log moneyness log(K/S0).
        y: sigma * sqrt(T).
        d: delta.
        rho: r * T.
    
    Returns:
        b_- value.
    """
    return (kappa + np.log(2.0 * Phi(d * y)) - rho + 0.5 * y**2) / y


def phi_skewnorm(x: Union[float, np.ndarray], alpha: float) -> Union[float, np.ndarray]:
    """One-parameter skew-normal PDF.
    
    phi(x; alpha) = 2 * phi(x) * Phi(alpha * x)
    
    Args:
        x: Evaluation point(s).
        alpha: Skew-normal shape parameter.
    
    Returns:
        Skew-normal PDF values.
    """
    return 2.0 * phi(x) * Phi(alpha * x)


def extended_skewnorm_pdf(
    x: Union[float, np.ndarray],
    alpha: float,
    tau: float
) -> Union[float, np.ndarray]:
    """Extended skew-normal PDF.
    
    phi(x; alpha, tau) = phi(x) * Phi(tau*sqrt(1+alpha^2) + alpha*x) / Phi(tau)
    
    Args:
        x: Evaluation point(s).
        alpha: Skew-normal shape parameter.
        tau: Extension parameter (tail index).
    
    Returns:
        Extended skew-normal PDF values.
    """
    # Stable computation of Phi(tau) via log-domain if needed
    phi_tau = Phi(tau)
    if phi_tau < 1e-300:
        # Very negative tau: use log-space
        log_phi_tau = norm.logcdf(tau)
        log_numer = norm.logpdf(x) + norm.logcdf(tau * np.sqrt(1.0 + alpha**2) + alpha * x)
        return np.exp(log_numer - log_phi_tau)
    return phi(x) * Phi(tau * np.sqrt(1.0 + alpha**2) + alpha * x) / phi_tau


def extended_skewnorm_cdf_quad(
    x: float,
    alpha: float,
    tau: float
) -> float:
    """Extended skew-normal CDF via numerical integration.
    
    Phi(x; alpha, tau) = (1/Phi(tau)) * integral_{-tau}^{infty} Phi(sqrt(1+alpha^2)*x - alpha*u) * phi(u) du
    
    Note: Custom implementation - Context7 found no library equivalent for extended skewnorm CDF.
    
    Args:
        x: Upper limit.
        alpha: Shape parameter.
        tau: Extension parameter.
    
    Returns:
        Extended skew-normal CDF value.
    """
    def integrand(u: float) -> float:
        return Phi(np.sqrt(1.0 + alpha**2) * x - alpha * u) * phi(u)
    
    # Integrate from -tau to +infinity (use large upper limit)
    upper = max(10.0, abs(tau) + 10.0)
    val, _ = quad(integrand, -tau, upper, limit=200)
    denom = Phi(tau)
    if denom < 1e-300:
        return 0.0
    return val / denom


def extended_skewnorm_cdf_vec(
    x: np.ndarray,
    alpha: float,
    tau: float
) -> np.ndarray:
    """Vectorized version of extended_skewnorm_cdf_quad."""
    return np.array([extended_skewnorm_cdf_quad(xi, alpha, tau) for xi in np.atleast_1d(x)])


def call_price(
    S0: float,
    K: Union[float, np.ndarray],
    T: float,
    r: float,
    sigma: float,
    delta: float
) -> Union[float, np.ndarray]:
    """Skew-normal European call price.
    
    C = S0 * [1 - Phi(b_+; alpha_SN, delta*sigma*sqrt(T))] - K*exp(-rT)*[1 - Phi(b_-; alpha_SN)]
    
    where Phi(b_+; alpha_SN, tau) is the extended skew-normal CDF.
    
    For delta=0, reduces exactly to Black-Scholes.
    
    Args:
        S0: Initial asset price.
        K: Strike(s).
        T: Maturity.
        r: Risk-free rate.
        sigma: Volatility.
        delta: Skew parameter in (-1, 1).
    
    Returns:
        Call price(s).
    """
    K_arr = np.atleast_1d(np.asarray(K, dtype=float))
    scalar = np.isscalar(K)
    
    alpha_SN = alpha_sn_from_delta(delta)
    y = sigma * np.sqrt(T)
    rho = r * T
    tau = delta * y  # delta * sigma * sqrt(T)
    
    kappa_arr = np.log(K_arr / S0)
    bp = b_plus(kappa_arr, y, delta, rho)  # array
    bm = b_minus(kappa_arr, y, delta, rho)  # array
    
    # Phi(b_-; alpha_SN) = one-parameter skew-normal CDF at b_minus
    # = integral_{-inf}^{b_-} phi_skewnorm(u, alpha_SN) du
    # = 2 * int_{-inf}^{b_-} phi(u)*Phi(alpha_SN*u) du
    # This equals the standard skewnorm CDF (scipy parameterization)
    # scipy.stats.skewnorm.cdf(x, a=alpha_SN) = Phi_skewnorm(x; alpha_SN)
    from scipy.stats import skewnorm
    Phi_bm = skewnorm.cdf(bm, a=alpha_SN)  # Phi(b_-; alpha_SN)
    
    # Phi(b_+; alpha_SN, tau) = extended skew-normal CDF
    Phi_bp_ext = extended_skewnorm_cdf_vec(bp, alpha_SN, tau)
    
    C = S0 * (1.0 - Phi_bp_ext) - K_arr * np.exp(-rho) * (1.0 - Phi_bm)
    C = np.maximum(C, np.maximum(S0 - K_arr * np.exp(-rho), 0.0))
    
    return float(C[0]) if scalar else C


def put_price(
    S0: float,
    K: Union[float, np.ndarray],
    T: float,
    r: float,
    sigma: float,
    delta: float
) -> Union[float, np.ndarray]:
    """Skew-normal European put price via put-call parity.
    
    P = K*exp(-rT)*Phi(b_-; alpha_SN) - S0*Phi(b_+; alpha_SN, delta*sigma*sqrt(T))
    
    Args:
        S0: Initial asset price.
        K: Strike(s).
        T: Maturity.
        r: Risk-free rate.
        sigma: Volatility.
        delta: Skew parameter in (-1, 1).
    
    Returns:
        Put price(s).
    """
    C = call_price(S0, K, T, r, sigma, delta)
    K_arr = np.atleast_1d(np.asarray(K, dtype=float))
    scalar = np.isscalar(K)
    C_arr = np.atleast_1d(np.asarray(C, dtype=float))
    # Put-call parity: P = C - S0 + K*exp(-rT)
    P = C_arr - S0 + K_arr * np.exp(-r * T)
    P = np.maximum(P, 0.0)
    return float(P[0]) if scalar else P


def call_price_integration(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    delta: float
) -> float:
    """European call price via direct payoff integration under skew-normal density.
    
    C = exp(-rT) * integral (S0*exp(rT+x) - K)^+ * p(T,x) dx
    
    where p(T,x) is the normalized skew-normal density of log-returns.
    
    Args:
        S0: Initial asset price.
        K: Strike.
        T: Maturity.
        r: Risk-free rate.
        sigma: Volatility.
        delta: Skew parameter.
    
    Returns:
        Call price via numerical integration.
    """
    alpha_SN = alpha_sn_from_delta(delta)
    mu_s = mu_star(T, sigma, delta)
    scale = sigma * np.sqrt(T)
    
    def log_return_density(x: float) -> float:
        """p(T,x) = (1/scale) * phi_skewnorm((x + mu_s)/scale; alpha_SN)"""
        z = (x + mu_s) / scale
        return (1.0 / scale) * phi_skewnorm(z, alpha_SN)
    
    def integrand(x: float) -> float:
        payoff = max(S0 * np.exp(r * T + x) - K, 0.0)
        return payoff * log_return_density(x)
    
    # Integration range: from log(K/S0) - r*T (effective lower bound) to large positive
    lower = np.log(K / S0) - r * T  # effective lower bound where payoff > 0
    upper = mu_s + 8.0 * scale  # 8-sigma upper cutoff
    lower = min(lower, mu_s - 8.0 * scale)
    
    val, _ = quad(integrand, lower, upper, limit=500)
    return np.exp(-r * T) * val


def black_scholes_call(
    S0: float,
    K: Union[float, np.ndarray],
    T: float,
    r: float,
    sigma: float
) -> Union[float, np.ndarray]:
    """Standard Black-Scholes call price formula.
    
    C_BS = S0*Phi(d1) - K*exp(-rT)*Phi(d2)
    d1 = (log(S0/K) + (r + sigma^2/2)*T) / (sigma*sqrt(T))
    d2 = d1 - sigma*sqrt(T)
    
    Args:
        S0: Initial asset price.
        K: Strike(s).
        T: Maturity.
        r: Risk-free rate.
        sigma: Volatility.
    
    Returns:
        Black-Scholes call price(s).
    """
    K_arr = np.atleast_1d(np.asarray(K, dtype=float))
    scalar = np.isscalar(K)
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S0 / K_arr) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    C = S0 * Phi(d1) - K_arr * np.exp(-r * T) * Phi(d2)
    return float(C[0]) if scalar else C

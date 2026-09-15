"""
Skew-Normal Local Volatility (SNLV) Model.

Dupire local half-variance associated with the skew-normal call price family.
Explicit formula (r=0):
    v_L(t, kappa) = sigma^2/2 * [1 - delta * R(b_+(kappa,y,delta,0), alpha_SN, delta*y)]

where:
    y = sigma * sqrt(t)
    alpha_SN = delta / sqrt(1 - delta^2)
    b_+(kappa, y, d, rho) = [kappa + log(2*Phi(d*y)) - rho - y^2/2] / y
    Delta(x, alpha, tau) = Phi(x*sqrt(1+alpha^2) + alpha*tau) - Phi(x; alpha, tau)
    R(x, alpha, tau) = [phi(tau)/Phi(tau)] * Delta(x, alpha, tau) / phi(x; alpha, tau)

Theoretical bounds: sigma^2/2*(1-delta^2) <= v_L <= sigma^2/2
"""
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
from scipy.interpolate import RegularGridInterpolator
from typing import Union, Tuple
import warnings

# Using scipy.stats.norm - Context7 confirmed
phi = norm.pdf
Phi = norm.cdf


def alpha_sn_from_delta(delta: float) -> float:
    """Compute alpha_SN = delta / sqrt(1 - delta^2)."""
    if abs(delta) >= 1.0:
        raise ValueError(f"delta must be in (-1, 1), got {delta}")
    return delta / np.sqrt(1.0 - delta**2)


def b_plus_lv(
    kappa: Union[float, np.ndarray],
    y: float,
    delta: float,
    rho: float = 0.0
) -> Union[float, np.ndarray]:
    """Compute b_+(kappa, y, delta, rho) = [kappa + log(2*Phi(delta*y)) - rho - y^2/2] / y."""
    return (kappa + np.log(2.0 * Phi(delta * y)) - rho - 0.5 * y**2) / y


def extended_skewnorm_cdf_scalar(x: float, alpha: float, tau: float) -> float:
    """Extended skew-normal CDF for scalar input via numerical integration.
    
    Phi(x; alpha, tau) = (1/Phi(tau)) * int_{-tau}^{+inf} Phi(sqrt(1+alpha^2)*x - alpha*u) * phi(u) du
    
    Custom - Context7 found no library equivalent.
    """
    def integrand(u: float) -> float:
        return Phi(np.sqrt(1.0 + alpha**2) * x - alpha * u) * phi(u)
    
    upper = max(15.0, abs(tau) + 15.0)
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
    """Vectorized extended skew-normal CDF."""
    return np.array([extended_skewnorm_cdf_scalar(float(xi), alpha, tau) for xi in np.atleast_1d(x)])


def extended_skewnorm_pdf(
    x: Union[float, np.ndarray],
    alpha: float,
    tau: float
) -> Union[float, np.ndarray]:
    """Extended skew-normal PDF: phi(x; alpha, tau) = phi(x)*Phi(tau*sqrt(1+alpha^2)+alpha*x)/Phi(tau)."""
    denom = Phi(tau)
    if denom < 1e-300:
        log_denom = norm.logcdf(tau)
        log_numer = norm.logpdf(x) + norm.logcdf(tau * np.sqrt(1.0 + alpha**2) + alpha * x)
        return np.exp(log_numer - log_denom)
    return phi(x) * Phi(tau * np.sqrt(1.0 + alpha**2) + alpha * x) / denom


def mills_ratio_neg(tau: float) -> float:
    """Compute phi(tau)/Phi(tau) stably for possibly negative tau.
    
    For very negative tau, uses log-space: log(phi) - log(Phi).
    """
    if tau > -30.0:
        phi_tau = phi(tau)
        Phi_tau = Phi(tau)
        if Phi_tau < 1e-300:
            # Use Mills ratio approximation: phi(x)/Phi(x) ~ -x for x -> -inf
            return phi(tau) / max(Phi(tau), 1e-300)
        return phi_tau / Phi_tau
    else:
        # Asymptotic: phi(x)/Phi(x) ~ -x as x -> -inf
        return -tau  # placeholder for extreme negative


def Delta_func(
    x: Union[float, np.ndarray],
    alpha: float,
    tau: float
) -> Union[float, np.ndarray]:
    """Compute Delta(x, alpha, tau) = Phi(x*sqrt(1+alpha^2) + alpha*tau) - Phi(x; alpha, tau).
    
    Custom - Context7 found no library equivalent (paper formula).
    """
    term1 = Phi(x * np.sqrt(1.0 + alpha**2) + alpha * tau)
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    term2 = extended_skewnorm_cdf_vec(x_arr, alpha, tau)
    result = term1 - term2
    if np.isscalar(x):
        return float(result[0])
    return result


def R_func(
    x: Union[float, np.ndarray],
    alpha: float,
    tau: float
) -> Union[float, np.ndarray]:
    """Compute R(x, alpha, tau) = [phi(tau)/Phi(tau)] * Delta(x,alpha,tau) / phi(x;alpha,tau).
    
    Custom - Context7 found no library equivalent (paper formula).
    """
    mills = mills_ratio_neg(tau)
    delta_val = Delta_func(x, alpha, tau)
    pdf_ext = extended_skewnorm_pdf(x, alpha, tau)
    # Avoid division by zero
    denom = np.where(np.abs(pdf_ext) < 1e-300, np.nan, pdf_ext)
    result = mills * delta_val / denom
    return result


def local_half_variance(
    kappa: Union[float, np.ndarray],
    t: float,
    sigma: float,
    delta: float
) -> Union[float, np.ndarray]:
    """Compute local half-variance v_L(t, kappa) for the SNLV model (r=0).
    
    v_L(t, kappa) = sigma^2/2 * [1 - delta * R(b_+(kappa,y,delta,0), alpha_SN, delta*y)]
    
    Theoretical bounds:
        sigma^2/2*(1-delta^2) <= v_L <= sigma^2/2
    
    Args:
        kappa: Log moneyness log(S/S0), scalar or array.
        t: Time (t > 0).
        sigma: Volatility parameter.
        delta: Skew parameter in (-1, 1).
    
    Returns:
        Local half-variance values.
    """
    if t <= 0:
        raise ValueError(f"t must be > 0, got {t}")
    alpha_SN = alpha_sn_from_delta(delta)
    y = sigma * np.sqrt(t)
    tau = delta * y  # delta * sigma * sqrt(t)
    
    kappa_arr = np.atleast_1d(np.asarray(kappa, dtype=float))
    scalar = np.isscalar(kappa)
    
    bp = b_plus_lv(kappa_arr, y, delta, 0.0)
    R = np.array([R_func(float(b), alpha_SN, tau) for b in bp])
    
    vL = 0.5 * sigma**2 * (1.0 - delta * R)
    # Clip to theoretical bounds; replace NaN (extreme kappa at small t) with boundary value
    lo = 0.5 * sigma**2 * (1.0 - delta**2)
    hi = 0.5 * sigma**2
    # NaN arises when pdf_ext underflows at extreme kappa; choose boundary based on sign(kappa*delta)
    nan_mask = np.isnan(vL)
    if np.any(nan_mask):
        boundary = np.where(kappa_arr[nan_mask] * delta < 0, lo, hi)
        vL[nan_mask] = boundary
    vL = np.clip(vL, lo, hi)

    return float(vL[0]) if scalar else vL


def local_half_variance_t0_extension(
    kappa: Union[float, np.ndarray],
    sigma: float,
    delta: float
) -> Union[float, np.ndarray]:
    """Time-zero extension of local half-variance.
    
    v_L(0, kappa) = sigma^2/2*(1-delta^2)  if kappa*delta < 0
    v_L(0, kappa) = sigma^2/2              if kappa*delta > 0
    v_L(0, 0)     = sigma^2/2*(1 + delta*(2/pi - 1))  (ATM special value from paper)
    
    Custom - Context7 found no library equivalent.
    """
    kappa_arr = np.atleast_1d(np.asarray(kappa, dtype=float))
    scalar = np.isscalar(kappa)
    
    lo = 0.5 * sigma**2 * (1.0 - delta**2)
    hi = 0.5 * sigma**2
    # ATM: approximate special value from theory
    atm_val = 0.5 * sigma**2 * (1.0 + delta * (2.0 / np.pi - 1.0))
    
    result = np.where(
        kappa_arr * delta < 0, lo,
        np.where(kappa_arr * delta > 0, hi, atm_val)
    )
    return float(result[0]) if scalar else result


def build_lv_interpolator(
    sigma: float,
    delta: float,
    T: float,
    n_t: int = 40,
    n_kappa: int = 80,
    kappa_range: float = 4.0,
) -> RegularGridInterpolator:
    """Pre-compute local half-variance on a 2D grid and return a fast interpolator.

    Uses a log-spaced time grid concentrated near zero to capture the singularity,
    and a uniform kappa grid.  Values outside the grid are clipped to bounds.

    Args:
        sigma: Volatility.
        delta: Skew parameter.
        T: Simulation horizon.
        n_t: Number of interior time nodes (excludes t=0).
        n_kappa: Number of kappa nodes.
        kappa_range: Half-width of the kappa grid.

    Returns:
        A scipy RegularGridInterpolator that maps (t, kappa) -> v_L.
    """
    lo = 0.5 * sigma**2 * (1.0 - delta**2)
    hi = 0.5 * sigma**2

    # Log-spaced time grid (skip t=0; handle via t0 extension)
    t_nodes = np.geomspace(T / 1000.0, T, n_t)
    kappa_nodes = np.linspace(-kappa_range, kappa_range, n_kappa)

    grid = np.zeros((n_t, n_kappa))
    for i, t_i in enumerate(t_nodes):
        row = local_half_variance(kappa_nodes, t_i, sigma, delta)
        grid[i, :] = np.clip(row, lo, hi)

    interp = RegularGridInterpolator(
        (t_nodes, kappa_nodes),
        grid,
        method='linear',
        bounds_error=False,
        fill_value=None,  # extrapolate at boundaries
    )
    return interp, t_nodes, lo, hi


def simulate_snlv_sde(
    S0: float,
    sigma: float,
    delta: float,
    T: float,
    N: int,
    n_paths: int,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate the SNLV log-price SDE using Euler-Maruyama with a pre-computed grid.

    dX_t = -v_L(t, X_t) dt + sqrt(2*v_L(t, X_t)) dW_t,  X_0 = 0.

    The local half-variance v_L is pre-computed on a coarse (t, kappa) grid and
    interpolated during the simulation, giving a large speed-up over per-step
    numerical integration.

    Args:
        S0: Initial asset price (used only to name the log-price correctly).
        sigma: Volatility.
        delta: Skew parameter.
        T: Time horizon.
        N: Number of Euler-Maruyama time steps.
        n_paths: Number of Monte Carlo paths.
        seed: Random seed.

    Returns:
        t_grid: Time grid of shape (N+1,).
        X: Log-price paths of shape (n_paths, N+1).
    """
    lo = 0.5 * sigma**2 * (1.0 - delta**2)
    hi = 0.5 * sigma**2

    # Pre-compute the local-variance surface on a grid
    interp, t_nodes, _, _ = build_lv_interpolator(sigma, delta, T, n_t=40, n_kappa=80)
    t_min_grid = t_nodes[0]

    rng = np.random.default_rng(seed)
    t_grid = np.linspace(0.0, T, N + 1)
    dt = T / N
    sqrt_dt = np.sqrt(dt)

    X = np.zeros((n_paths, N + 1))

    for i in range(N):
        t_i = t_grid[i]
        kappa_i = X[:, i]

        if t_i < t_min_grid:
            # Use t=0 extension for the very first step(s)
            vL_i = local_half_variance_t0_extension(kappa_i, sigma, delta)
        else:
            pts = np.column_stack([np.full(n_paths, t_i), kappa_i])
            vL_i = interp(pts)

        vL_i = np.clip(vL_i, lo, hi)
        dW = rng.normal(0.0, sqrt_dt, size=n_paths)
        X[:, i + 1] = X[:, i] - vL_i * dt + np.sqrt(2.0 * vL_i) * dW

    return t_grid, X

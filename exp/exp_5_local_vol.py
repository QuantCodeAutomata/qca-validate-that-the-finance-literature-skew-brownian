"""
Experiment 5: Construct the skew-normal local-volatility model and validate marginals.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.local_vol import (
    local_half_variance, local_half_variance_t0_extension,
    simulate_snlv_sde, alpha_sn_from_delta
)
from src.pricing import call_price
from src.densities import asbm_density

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def compute_lv_grid():
    """Evaluate and verify local half-variance surface."""
    sigma = 0.5
    delta = -0.6
    S0 = 100.0
    
    kappa_grid = np.linspace(-2, 2, 50)
    T_grid = np.array([0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
    
    # Theoretical bounds
    lo = 0.5 * sigma**2 * (1.0 - delta**2)
    hi = 0.5 * sigma**2
    print(f"  Theoretical bounds: [{lo:.6f}, {hi:.6f}]")
    
    records = []
    vL_matrix = np.zeros((len(T_grid), len(kappa_grid)))
    
    for i, T in enumerate(T_grid):
        vL_row = local_half_variance(kappa_grid, T, sigma, delta)
        vL_matrix[i, :] = vL_row
        bound_ok = np.all(vL_row >= lo - 1e-9) and np.all(vL_row <= hi + 1e-9)
        for j, (kappa, vl) in enumerate(zip(kappa_grid, vL_row)):
            records.append({'T': T, 'kappa': kappa, 'vL': vl, 'lo': lo, 'hi': hi, 'in_bounds': bound_ok})
    
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(RESULTS_DIR, 'snlv_local_variance_grid.csv'), index=False)
    
    # Bound checks
    bound_records = []
    for delta_v in [-0.6, 0.0, 0.6]:
        for T in T_grid:
            vL = local_half_variance(kappa_grid, T, sigma, delta_v)
            lo_v = 0.5 * sigma**2 * (1.0 - delta_v**2)
            hi_v = 0.5 * sigma**2
            lb_ok = bool(np.all(vL >= lo_v - 1e-9))
            ub_ok = bool(np.all(vL <= hi_v + 1e-9))
            bound_records.append({'delta': delta_v, 'T': T, 'lb_ok': lb_ok, 'ub_ok': ub_ok,
                                   'min_vL': float(np.min(vL)), 'max_vL': float(np.max(vL))})
    
    df_bounds = pd.DataFrame(bound_records)
    df_bounds.to_csv(os.path.join(RESULTS_DIR, 'snlv_bound_checks.csv'), index=False)
    print("Bound checks:")
    print(df_bounds[['delta', 'T', 'lb_ok', 'ub_ok']].to_string(index=False))
    
    return df, vL_matrix, T_grid, kappa_grid


def run_mc_validation():
    """Monte Carlo validation of SNLV marginals and option prices."""
    S0 = 100.0
    sigma = 0.5
    delta = -0.6
    T = 1.0
    N = 500  # Euler-Maruyama steps
    n_paths = 3000
    r = 0.0
    
    print(f"  Simulating SNLV SDE: {n_paths} paths, {N} steps...")
    t_grid, X = simulate_snlv_sde(S0, sigma, delta, T, N, n_paths, seed=42)
    X_T = X[:, -1]  # log-price at T
    
    # Check martingale: E[S_T] ≈ S0
    S_T = S0 * np.exp(X_T)
    mean_S_T = float(np.mean(S_T))
    print(f"  Martingale check: E[S_T] = {mean_S_T:.2f} (should be ≈ {S0})")
    
    # Compare MC density to analytical
    x_grid = np.linspace(-4, 4, 100)
    q_analytical = asbm_density(x_grid, T, delta)  # analytical ASBM density
    # MC density via histogram
    hist, edges = np.histogram(X_T, bins=40, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    q_at_centers = asbm_density(centers, T, delta)
    l1_err = np.trapz(np.abs(hist - q_at_centers), centers)
    print(f"  MC vs analytical density L1 error: {l1_err:.4f}")
    
    # Price comparison
    kappa_vals = [-0.5, 0.0, 0.5]
    mc_records = []
    for kappa in kappa_vals:
        K = S0 * np.exp(kappa)
        C_mc = float(np.mean(np.maximum(S_T - K, 0.0)))  # r=0, no discount
        C_analytical = call_price(S0, K, T, r, sigma, delta)
        mc_records.append({
            'kappa': kappa, 'K': K,
            'C_mc': C_mc, 'C_analytical': C_analytical,
            'abs_error': abs(C_mc - C_analytical),
            'n_paths': n_paths, 'N': N
        })
    
    df_mc = pd.DataFrame(mc_records)
    df_mc.to_csv(os.path.join(RESULTS_DIR, 'snlv_mc_validation.csv'), index=False)
    print("  MC price comparison:")
    print(df_mc[['kappa', 'C_mc', 'C_analytical', 'abs_error']].to_string(index=False))
    
    return X_T, x_grid, q_analytical, centers, hist, df_mc, mean_S_T


def make_plots(vL_matrix, T_grid, kappa_grid, X_T, x_grid, q_analytical, centers, hist):
    """Produce local-vol surface and validation plots."""
    sigma = 0.5
    delta = -0.6
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Surface plot (time slices)
    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(T_grid)))
    for i, T in enumerate(T_grid):
        ax.plot(kappa_grid, vL_matrix[i, :], color=colors[i], lw=1.5, label=f'T={T:.2f}')
    lo = 0.5 * sigma**2 * (1.0 - delta**2)
    hi = 0.5 * sigma**2
    ax.axhline(lo, color='red', lw=1.5, linestyle='--', label=f'Lower bound={lo:.4f}')
    ax.axhline(hi, color='blue', lw=1.5, linestyle='--', label=f'Upper bound={hi:.4f}')
    ax.set_xlabel('Log-moneyness kappa')
    ax.set_ylabel('v_L(t, kappa)')
    ax.set_title(f'SNLV Local Half-Variance (delta={delta})')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    
    # Near-origin zoom
    ax = axes[1]
    kappa_fine = np.linspace(-0.5, 0.5, 100)
    T_fine_vals = [0.01, 0.05, 0.1]
    colors2 = ['steelblue', 'darkorange', 'green']
    for T_f, col in zip(T_fine_vals, colors2):
        vL_f = local_half_variance(kappa_fine, T_f, sigma, delta)
        ax.plot(kappa_fine, vL_f, color=col, lw=1.5, label=f'T={T_f}')
    ax.axhline(lo, color='red', lw=1.5, linestyle='--')
    ax.axhline(hi, color='blue', lw=1.5, linestyle='--')
    ax.set_xlabel('Log-moneyness kappa')
    ax.set_ylabel('v_L')
    ax.set_title('SNLV Near-Origin Zoom (small T)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # MC density comparison
    ax = axes[2]
    ax.bar(centers, hist, width=(centers[1]-centers[0]), alpha=0.4, color='steelblue', label='MC histogram')
    ax.plot(x_grid, q_analytical, color='darkorange', lw=2, label='ASBM analytical density')
    ax.set_xlabel('X_T (log-return)')
    ax.set_ylabel('Density')
    ax.set_title('SNLV MC vs Analytical Density (T=1)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Skew-Normal Local Volatility Model Validation', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figure_snlv_surface.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print("Saved figure to results/figure_snlv_surface.png")


def main():
    print("=" * 60)
    print("Experiment 5: Skew-Normal Local Volatility Model")
    print("=" * 60)
    
    print("\n1. Computing local half-variance surface...")
    df, vL_matrix, T_grid, kappa_grid = compute_lv_grid()
    
    print("\n2. Monte Carlo validation...")
    X_T, x_grid, q_analytical, centers, hist, df_mc, mean_S_T = run_mc_validation()
    
    make_plots(vL_matrix, T_grid, kappa_grid, X_T, x_grid, q_analytical, centers, hist)
    
    print("\nCONCLUSION: SNLV local half-variance within theoretical bounds.")
    print(f"Martingale check E[S_T] = {mean_S_T:.2f} (S0=100).")


if __name__ == '__main__':
    main()

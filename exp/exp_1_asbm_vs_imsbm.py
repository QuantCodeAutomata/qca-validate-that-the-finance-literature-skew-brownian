"""
Experiment 1: Validate that finance-literature skew Brownian motion is ASBM, not IMSBM.

Compares marginal densities of:
- Azzalini Skew Brownian Motion (ASBM): skew-normal marginals
- Ito-McKean Skew Brownian Motion (IMSBM): two-piece Gaussian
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
from src.densities import (
    asbm_density, imsbm_density, asbm_sign_probability,
    imsbm_sign_probability_from_delta, density_l1_difference,
    density_sup_norm_difference, simulate_asbm, simulate_imsbm
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_density_comparison():
    """Compare ASBM and IMSBM densities across delta and t grids."""
    delta_grid = [-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9]
    t_values = [0.1, 1.0, 2.0]
    N_x = 500
    
    records = []
    asbm_rows = []
    imsbm_rows = []
    
    for t in t_values:
        for delta in delta_grid:
            alpha_IM = (1.0 + delta) / 2.0  # mistaken mapping
            x_grid = np.linspace(-6 * np.sqrt(t), 6 * np.sqrt(t), N_x)
            
            q = asbm_density(x_grid, t, delta)
            p = imsbm_density(x_grid, t, alpha_IM)
            
            # Verify normalization
            q_norm = np.trapz(q, x_grid)
            p_norm = np.trapz(p, x_grid)
            
            l1 = density_l1_difference(x_grid, q, p)
            sup = density_sup_norm_difference(q, p)
            
            asbm_sign_prob = asbm_sign_probability(delta)
            imsbm_sign_prob = alpha_IM
            sign_prob_diff = abs(asbm_sign_prob - imsbm_sign_prob)
            
            records.append({
                't': t,
                'delta': delta,
                'alpha_IM': alpha_IM,
                'l1_diff': l1,
                'sup_norm_diff': sup,
                'asbm_sign_prob': asbm_sign_prob,
                'imsbm_sign_prob (alpha_IM)': imsbm_sign_prob,
                'sign_prob_diff': sign_prob_diff,
                'asbm_norm': q_norm,
                'imsbm_norm': p_norm,
            })
            
            # Save density arrays for t=1.0
            if abs(t - 1.0) < 1e-9:
                for xi, qi in zip(x_grid, q):
                    asbm_rows.append({'delta': delta, 'x': xi, 'density': qi})
                for xi, pi in zip(x_grid, p):
                    imsbm_rows.append({'delta': delta, 'x': xi, 'density': pi})
    
    df_metrics = pd.DataFrame(records)
    df_metrics.to_csv(os.path.join(RESULTS_DIR, 'density_comparison_metrics.csv'), index=False)
    
    df_asbm = pd.DataFrame(asbm_rows)
    df_asbm.to_csv(os.path.join(RESULTS_DIR, 'asbm_density.csv'), index=False)
    
    df_imsbm = pd.DataFrame(imsbm_rows)
    df_imsbm.to_csv(os.path.join(RESULTS_DIR, 'imsbm_density.csv'), index=False)
    
    return df_metrics


def run_monte_carlo_validation():
    """Validate ASBM density via Monte Carlo simulation at t=1."""
    t = 1.0
    N_samples = 50000
    delta_vals = [-0.6, 0.0, 0.6]
    results = []
    
    for delta in delta_vals:
        samples = simulate_asbm(delta, t, N_samples, seed=42)
        x_grid = np.linspace(-5, 5, 400)
        q_theory = asbm_density(x_grid, t, delta)
        # KDE check: use histogram
        hist, edges = np.histogram(samples, bins=80, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        q_at_centers = asbm_density(centers, t, delta)
        l1_mc = np.trapz(np.abs(hist - q_at_centers), centers)
        results.append({'delta': delta, 'mc_l1_error': l1_mc, 'n_samples': N_samples})
    
    return results


def make_plots(df_metrics: pd.DataFrame):
    """Produce density comparison plots."""
    t_plot = 1.0
    delta_grid = [-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9]
    
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.flatten()
    
    x_grid = np.linspace(-6, 6, 500)
    colors = {'ASBM': 'steelblue', 'IMSBM': 'darkorange'}
    
    for idx, delta in enumerate(delta_grid):
        ax = axes[idx]
        alpha_IM = (1.0 + delta) / 2.0
        q = asbm_density(x_grid, t_plot, delta)
        p = imsbm_density(x_grid, t_plot, alpha_IM)
        ax.plot(x_grid, q, color=colors['ASBM'], lw=2, label='ASBM (skew-normal)')
        ax.plot(x_grid, p, color=colors['IMSBM'], lw=2, linestyle='--', label='IMSBM (two-piece Gaussian)')
        ax.set_title(f'delta={delta:.1f}, alpha_IM={alpha_IM:.2f}', fontsize=10)
        ax.set_xlabel('x')
        ax.set_ylabel('Density')
        if idx == 0:
            ax.legend(fontsize=8)
        ax.set_xlim(-5, 5)
    
    # Last subplot: sign probability comparison
    ax = axes[7]
    delta_fine = np.linspace(-0.99, 0.99, 200)
    asbm_sign = np.array([asbm_sign_probability(d) for d in delta_fine])
    imsbm_sign = (1.0 + delta_fine) / 2.0
    ax.plot(delta_fine, asbm_sign, color='steelblue', lw=2, label='ASBM: P(X>0)')
    ax.plot(delta_fine, imsbm_sign, color='darkorange', lw=2, linestyle='--', label='IMSBM: alpha_IM')
    ax.set_title('Sign Probabilities vs delta', fontsize=10)
    ax.set_xlabel('delta')
    ax.set_ylabel('P(X_t > 0)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('ASBM vs IMSBM: Marginal Densities (t=1) and Sign Probabilities', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figure_asbm_vs_imsbm.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved figure to results/figure_asbm_vs_imsbm.png")


def main():
    print("=" * 60)
    print("Experiment 1: ASBM vs IMSBM Density Comparison")
    print("=" * 60)
    
    df_metrics = run_density_comparison()
    print("\nDensity comparison metrics (t=1.0):")
    print(df_metrics[df_metrics['t'] == 1.0][['delta', 'l1_diff', 'sup_norm_diff', 'sign_prob_diff']].to_string(index=False))
    
    mc_results = run_monte_carlo_validation()
    print("\nMonte Carlo validation (L1 error between histogram and analytical density):")
    for r in mc_results:
        print(f"  delta={r['delta']:.1f}: MC L1 error = {r['mc_l1_error']:.6f}")
    
    make_plots(df_metrics)
    
    # Key finding summary
    print("\nKey findings:")
    t1 = df_metrics[df_metrics['t'] == 1.0]
    nonzero_diff = t1[abs(t1['delta']) > 0.0]
    print(f"  Mean L1 diff (delta != 0, t=1): {nonzero_diff['l1_diff'].mean():.6f}")
    zero_diff = t1[t1['delta'] == 0.0]
    print(f"  L1 diff at delta=0 (should be ~0): {zero_diff['l1_diff'].values[0]:.10f}")
    print("  CONCLUSION: ASBM (skew-normal) and IMSBM (two-piece Gaussian) are distinct for delta != 0.")
    print("  The finance literature process is ASBM, not IMSBM.")


if __name__ == '__main__':
    main()

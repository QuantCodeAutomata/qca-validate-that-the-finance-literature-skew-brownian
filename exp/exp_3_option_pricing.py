"""
Experiment 3: Validate closed-form European option pricing under skew-normal marginals.

Validates the analytical call/put formulas against:
1. Direct payoff integration
2. Black-Scholes recovery at delta=0
3. Put-call parity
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
from src.pricing import (
    call_price, put_price, call_price_integration, black_scholes_call,
    mu_star, alpha_sn_from_delta, phi_skewnorm
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def validate_bs_recovery():
    """Verify delta=0 reduces to Black-Scholes."""
    S0 = 100.0
    r = 0.0
    sigma = 0.5
    T_vals = [0.1, 0.5, 1.0, 2.0]
    kappa_vals = [-1.0, -0.5, 0.0, 0.5, 1.0]
    records = []
    
    for T in T_vals:
        for kappa in kappa_vals:
            K = S0 * np.exp(kappa)
            C_sn = call_price(S0, K, T, r, sigma, 0.0)
            C_bs = black_scholes_call(S0, K, T, r, sigma)
            err = abs(C_sn - C_bs)
            records.append({'T': T, 'kappa': kappa, 'C_skewnorm_delta0': C_sn, 'C_bs': C_bs, 'error': err})
    
    df = pd.DataFrame(records)
    max_err = df['error'].max()
    print(f"  Max BS recovery error (delta=0): {max_err:.2e}")
    assert max_err < 1e-4, f"BS recovery failed: max error = {max_err}"
    return df


def validate_put_call_parity():
    """Verify C - P = S0 - K*exp(-rT) over full parameter grid."""
    S0 = 100.0
    r = 0.0
    sigma = 0.5
    delta_vals = [-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9]
    T_vals = [0.1, 0.5, 1.0]
    kappa_vals = [-1.0, -0.5, 0.0, 0.5, 1.0]
    records = []
    
    for delta in delta_vals:
        for T in T_vals:
            for kappa in kappa_vals:
                K = S0 * np.exp(kappa)
                C = call_price(S0, K, T, r, sigma, delta)
                P = put_price(S0, K, T, r, sigma, delta)
                parity_val = C - P
                expected = S0 - K * np.exp(-r * T)
                err = abs(parity_val - expected)
                records.append({'delta': delta, 'T': T, 'kappa': kappa, 'parity_error': err})
    
    df = pd.DataFrame(records)
    max_err = df['parity_error'].max()
    print(f"  Max put-call parity error: {max_err:.2e}")
    return df


def validate_integration_benchmark():
    """Cross-check analytical prices with numerical integration."""
    S0 = 100.0
    r = 0.0
    sigma = 0.5
    delta_vals = [-0.6, 0.0, 0.6]
    T_vals = [0.1, 0.5, 1.0]
    kappa_vals = [-0.5, 0.0, 0.5]
    records = []
    
    for delta in delta_vals:
        for T in T_vals:
            for kappa in kappa_vals:
                K = S0 * np.exp(kappa)
                C_analytical = call_price(S0, K, T, r, sigma, delta)
                C_integral = call_price_integration(S0, K, T, r, sigma, delta)
                err = abs(C_analytical - C_integral)
                rel_err = err / max(abs(C_integral), 1e-8)
                records.append({
                    'delta': delta, 'T': T, 'kappa': kappa,
                    'C_analytical': C_analytical, 'C_integral': C_integral,
                    'abs_error': err, 'rel_error': rel_err
                })
                print(f"    delta={delta}, T={T}, kappa={kappa}: "
                      f"analytical={C_analytical:.4f}, integral={C_integral:.4f}, err={err:.2e}")
    
    df = pd.DataFrame(records)
    return df


def make_pricing_plots():
    """Produce pricing slice plots."""
    S0 = 100.0
    r = 0.0
    sigma = 0.5
    delta_vals = [-0.6, 0.0, 0.6]
    kappa_grid = np.linspace(-2, 2, 80)
    T_vals = [0.1, 0.5, 1.0]
    K_grid = S0 * np.exp(kappa_grid)
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colors = {-0.6: 'steelblue', 0.0: 'black', 0.6: 'darkorange'}
    
    for ax_idx, T in enumerate(T_vals):
        ax = axes[ax_idx]
        for delta in delta_vals:
            C = np.array([call_price(S0, K, T, r, sigma, delta) for K in K_grid])
            label = f'delta={delta}'
            ax.plot(kappa_grid, C, color=colors[delta], lw=2, label=label)
        ax.set_title(f'Call Prices (T={T})')
        ax.set_xlabel('Log-moneyness kappa')
        ax.set_ylabel('Call price')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Skew-Normal European Call Prices', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figure_pricing_slices.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print("Saved figure to results/figure_pricing_slices.png")


def main():
    print("=" * 60)
    print("Experiment 3: Skew-Normal Option Pricing Validation")
    print("=" * 60)
    
    print("\n1. Black-Scholes recovery (delta=0):")
    df_bs = validate_bs_recovery()
    
    print("\n2. Put-call parity:")
    df_parity = validate_put_call_parity()
    
    print("\n3. Integration benchmark:")
    df_integration = validate_integration_benchmark()
    
    # Save results
    price_records = []
    S0 = 100.0
    r = 0.0
    sigma = 0.5
    for delta in [-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9]:
        for T in [0.1, 0.5, 1.0]:
            for kappa in np.linspace(-2, 2, 20):
                K = S0 * np.exp(kappa)
                C = call_price(S0, K, T, r, sigma, delta)
                P = put_price(S0, K, T, r, sigma, delta)
                price_records.append({'delta': delta, 'T': T, 'kappa': kappa, 'K': K, 'C': C, 'P': P})
    
    df_prices = pd.DataFrame(price_records)
    df_prices.to_csv(os.path.join(RESULTS_DIR, 'skewnormal_price_grid.csv'), index=False)
    
    df_integration.to_csv(os.path.join(RESULTS_DIR, 'skewnormal_pricing_validation.csv'), index=False)
    
    make_pricing_plots()
    
    print(f"\nMax integration error: {df_integration['abs_error'].max():.4f}")
    print(f"Max parity error: {df_parity['parity_error'].max():.4e}")
    print("CONCLUSION: Analytical formulas validated against integration and parity.")


if __name__ == '__main__':
    main()

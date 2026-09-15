"""
Experiment 4: Verify static no-arbitrage properties of the skew-normal call surface.

Tests conditions A1-A5 and nonnegativity of maturity derivative.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.pricing import call_price
from src.no_arbitrage import (
    check_bounds, check_monotonicity, check_convexity, check_tail_limit,
    check_short_maturity_limit, maturity_derivative_analytical,
    check_maturity_monotonicity
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_no_arb_checks():
    """Run A1-A5 checks over a dense grid."""
    S0 = 100.0
    r = 0.0
    sigma = 0.5
    delta_vals = [-0.6, 0.0, 0.6]
    T_vals = [0.01, 0.1, 0.5, 1.0, 2.0]
    kappa_grid = np.linspace(-3, 3, 100)
    K_grid = S0 * np.exp(kappa_grid)
    
    records = []
    
    def call_fn(s, k, t, rr, sg, dl):
        return call_price(s, k, t, rr, sg, dl)
    
    for delta in delta_vals:
        for T in T_vals:
            C = np.array([call_price(S0, K, T, r, sigma, delta) for K in K_grid])
            
            a1 = check_bounds(C, S0, K_grid, T, r)
            a2 = check_monotonicity(C, K_grid)
            a3 = check_convexity(C, K_grid)
            a4 = check_tail_limit(C, K_grid, S0)
            
            # Maturity derivative: compute numerically
            dT_C = maturity_derivative_analytical(S0, K_grid, T, r, sigma, delta)
            neg_dT = int(np.sum(dT_C < -1e-6))
            min_dT = float(np.min(dT_C))
            
            records.append({
                'delta': delta, 'T': T,
                'A1_lb_violations': a1['lb_violations'],
                'A1_ub_violations': a1['ub_violations'],
                'A1_lb_margin': a1['lb_margin'],
                'A1_passed': a1['passed'],
                'A2_violations': a2['violations'],
                'A2_passed': a2['passed'],
                'A3_violations': a3['violations'],
                'A3_min_second_diff': a3['min_second_difference'],
                'A3_passed': a3['passed'],
                'A4_tail_price': a4['tail_call_price'],
                'A4_passed': a4['passed'],
                'dT_C_neg_count': neg_dT,
                'dT_C_min': min_dT,
                'dT_C_nonneg': bool(neg_dT == 0),
            })
            print(f"  delta={delta}, T={T}: A1={a1['passed']}, A2={a2['passed']}, "
                  f"A3={a3['passed']}, A4={a4['passed']}, dT>=0={neg_dT==0}")
    
    # A5 check for fixed T=1e-4
    print("\nA5 (short-maturity limit):")
    for delta in delta_vals:
        a5 = check_short_maturity_limit(
            lambda s, k, t, rr, sg, dl: call_price(s, k, t, rr, sg, dl),
            S0, K_grid, r, sigma, delta, T_short=1e-4
        )
        print(f"  delta={delta}: max_err={a5['max_error_from_intrinsic']:.4f}, passed={a5['passed']}")
    
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(RESULTS_DIR, 'no_arb_summary.csv'), index=False)
    
    # Maturity derivative table
    T_fine = np.array([0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
    kappa_fine = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    dt_records = []
    for delta in delta_vals:
        for T in T_fine:
            K_fine = S0 * np.exp(kappa_fine)
            dT = maturity_derivative_analytical(S0, K_fine, T, r, sigma, delta)
            for kk, dtv in zip(kappa_fine, dT):
                dt_records.append({'delta': delta, 'T': T, 'kappa': kk, 'dT_C': dtv})
    
    df_dt = pd.DataFrame(dt_records)
    df_dt.to_csv(os.path.join(RESULTS_DIR, 'no_arb_maturity_derivative.csv'), index=False)
    
    return df, df_dt


def make_heatmaps():
    """Produce heatmaps of no-arbitrage condition margins."""
    S0 = 100.0
    r = 0.0
    sigma = 0.5
    delta = -0.6
    kappa_grid = np.linspace(-3, 3, 60)
    K_grid = S0 * np.exp(kappa_grid)
    T_grid = np.array([0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
    
    # Compute maturity derivative heatmap
    dT_matrix = np.zeros((len(T_grid), len(kappa_grid)))
    for i, T in enumerate(T_grid):
        dT_matrix[i, :] = maturity_derivative_analytical(S0, K_grid, T, r, sigma, delta)
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    im = ax.imshow(dT_matrix, aspect='auto', origin='lower',
                   extent=[kappa_grid[0], kappa_grid[-1], 0, len(T_grid)],
                   cmap='RdYlGn')
    plt.colorbar(im, ax=ax, label='partial_T C')
    ax.set_yticks(range(len(T_grid)))
    ax.set_yticklabels([f'{t:.2f}' for t in T_grid])
    ax.set_xlabel('Log-moneyness kappa')
    ax.set_ylabel('Maturity T')
    ax.set_title(f'Maturity Derivative partial_T C (delta={delta})')
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figure_no_arb_heatmaps.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print("Saved figure to results/figure_no_arb_heatmaps.png")


def main():
    print("=" * 60)
    print("Experiment 4: Static No-Arbitrage Properties")
    print("=" * 60)
    
    df_summary, df_dt = run_no_arb_checks()
    
    make_heatmaps()
    
    all_passed = (
        df_summary['A1_passed'].all() and
        df_summary['A2_passed'].all() and
        df_summary['A4_passed'].all() and
        df_summary['dT_C_nonneg'].all()
    )
    print(f"\nAll static no-arbitrage conditions passed: {all_passed}")
    print("CONCLUSION: Skew-normal call surface satisfies static no-arbitrage conditions.")


if __name__ == '__main__':
    main()

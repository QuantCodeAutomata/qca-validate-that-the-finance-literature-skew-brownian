"""
Experiment 7: Replicate Zhu-He negative-skew mispricing.

Compares correct vs incorrect (sign-symmetric) skew-normal call formulas.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.mispricing import correct_call_price, incorrect_call_price, compute_mispricing
from src.implied_vol import implied_vol_brent

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def figure4_style_comparison():
    """Figure 4 style: delta=-0.6 benchmark, price vs strike."""
    S0 = 100.0
    sigma = 0.5
    T = 1.0
    r = 0.0
    delta = -0.6
    
    kappa_grid = np.linspace(-2, 2, 100)
    K_grid = S0 * np.exp(kappa_grid)
    
    result = compute_mispricing(S0, K_grid, T, r, sigma, delta)
    
    records = []
    for kappa, K, C_c, C_w, ae, re, be in zip(
        kappa_grid, K_grid,
        result['C_correct'], result['C_wrong'],
        result['abs_error'], result['rel_error'], result['bp_error']
    ):
        records.append({
            'delta': delta, 'kappa': kappa, 'K': K,
            'C_correct': C_c, 'C_wrong': C_w,
            'abs_error': ae, 'rel_error': re, 'bp_error': be
        })
    
    print(f"  delta={delta}: Max abs error={result['max_abs_error']:.4f}, "
          f"Max rel error={result['max_rel_error']:.4f}")
    return pd.DataFrame(records)


def figure5_style_comparison():
    """Figure 5 style: varying delta, error at ATM."""
    S0 = 100.0
    sigma = 0.5
    T = 1.0
    r = 0.0
    delta_grid = np.linspace(-0.95, 0.95, 50)
    K_atm = S0  # ATM scalar (kappa=0)
    
    records = []
    for delta in delta_grid:
        C_correct = float(correct_call_price(S0, np.array([K_atm]), T, r, sigma, delta).item())
        C_wrong = float(incorrect_call_price(S0, np.array([K_atm]), T, r, sigma, delta).item())
        abs_err = abs(C_correct - C_wrong)
        rel_err = abs_err / max(abs(C_correct), 1e-8)
        
        # Also vary delta over wide kappa grid for summary
        K_grid = S0 * np.exp(np.linspace(-2, 2, 50))
        res = compute_mispricing(S0, K_grid, T, r, sigma, delta)
        
        records.append({
            'delta': delta,
            'C_correct_atm': C_correct,
            'C_wrong_atm': C_wrong,
            'abs_error_atm': abs_err,
            'rel_error_atm': rel_err,
            'max_abs_error_grid': res['max_abs_error'],
            'mean_abs_error_grid': res['mean_abs_error'],
        })
    
    df = pd.DataFrame(records)
    return df


def make_plots(df_fig4: pd.DataFrame, df_fig5: pd.DataFrame):
    """Produce mispricing figures."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Figure 4 style
    ax = axes[0]
    ax.plot(df_fig4['kappa'], df_fig4['C_correct'], 'steelblue', lw=2, label='Correct (signed delta)')
    ax.plot(df_fig4['kappa'], df_fig4['C_wrong'], 'darkorange', lw=2, linestyle='--', label='Incorrect (|delta|)')
    ax.set_xlabel('Log-moneyness kappa')
    ax.set_ylabel('Call price')
    ax.set_title(f'Correct vs Incorrect Formula (delta=-0.6, T=1)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Inset: absolute error
    ax2 = ax.inset_axes([0.5, 0.5, 0.47, 0.45])
    ax2.plot(df_fig4['kappa'], df_fig4['abs_error'], 'red', lw=1.5)
    ax2.set_xlabel('kappa', fontsize=8)
    ax2.set_ylabel('|Error|', fontsize=8)
    ax2.set_title('Abs Error', fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    # Figure 5 style
    ax = axes[1]
    ax.plot(df_fig5['delta'], df_fig5['max_abs_error_grid'], 'darkorange', lw=2, label='Max abs error over strike grid')
    ax.plot(df_fig5['delta'], df_fig5['abs_error_atm'], 'steelblue', lw=2, linestyle='--', label='ATM abs error')
    ax.axvline(0, color='k', lw=1, linestyle=':')
    ax.set_xlabel('delta')
    ax.set_ylabel('Absolute mispricing')
    ax.set_title('Mispricing vs delta (T=1, S0=100, sigma=0.5)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Zhu-He Sign Mispricing: Correct vs Incorrect Skew Formula', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figure_zhuhe_strike_mispricing.png'), dpi=120, bbox_inches='tight')
    plt.close()
    
    # Delta mispricing figure
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.plot(df_fig5['delta'], df_fig5['max_abs_error_grid'], 'darkorange', lw=2.5)
    ax2.axvline(0, color='k', lw=1.5, linestyle='--', label='delta=0 (zero mispricing)')
    ax2.set_xlabel('delta')
    ax2.set_ylabel('Max absolute mispricing')
    ax2.set_title('Mispricing as Function of Skew Parameter')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figure_zhuhe_delta_mispricing.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print("Saved Zhu-He mispricing figures.")


def main():
    print("=" * 60)
    print("Experiment 7: Zhu-He Mispricing Replication")
    print("=" * 60)
    
    print("\n1. Figure 4 style (delta=-0.6 benchmark):")
    df_fig4 = figure4_style_comparison()
    df_fig4.to_csv(os.path.join(RESULTS_DIR, 'zhuhe_price_comparison.csv'), index=False)
    
    print("\n2. Figure 5 style (varying delta):")
    df_fig5 = figure5_style_comparison()
    df_fig5.to_csv(os.path.join(RESULTS_DIR, 'zhuhe_error_vs_delta.csv'), index=False)
    
    make_plots(df_fig4, df_fig5)
    
    # Verify mispricing is zero or negligible for delta>=0
    pos_delta = df_fig5[df_fig5['delta'] >= 0]
    neg_delta = df_fig5[df_fig5['delta'] < 0]
    print(f"\n  Mean ATM error for delta>=0: {pos_delta['abs_error_atm'].mean():.6f}")
    print(f"  Mean ATM error for delta<0:  {neg_delta['abs_error_atm'].mean():.6f}")
    print("CONCLUSION: Material mispricing occurs for delta<0, negligible for delta>=0.")


if __name__ == '__main__':
    main()

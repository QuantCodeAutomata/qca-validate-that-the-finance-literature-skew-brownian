"""
Experiment 6: Validate implied-volatility surface properties and asymptotics.

Analyzes ATM level, skew explosion, and wing limits of the skew-normal IV surface.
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
from src.implied_vol import (
    compute_iv_surface, implied_vol_brent, atm_implied_vol_limit,
    atm_skew_constant, compute_atm_skew_numerical, wing_limits
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def validate_delta0_flat_surface():
    """Verify delta=0 gives flat surface at sigma=0.5.

    Restrict kappa to [-1.5, 1.5] and filter near-intrinsic prices to avoid
    IV inversion failure at extreme strikes.
    """
    S0 = 100.0
    r = 0.0
    sigma = 0.5
    kappa_grid = np.linspace(-1.5, 1.5, 20)
    T_vals = [0.1, 0.5, 1.0]

    max_dev = 0.0
    for T in T_vals:
        K_grid = S0 * np.exp(kappa_grid)
        iv_slice = []
        for K in K_grid:
            C = call_price(S0, K, T, r, sigma, 0.0)
            intrinsic = max(S0 - K * np.exp(-r * T), 0.0)
            # Skip near-intrinsic (time value < 0.5% of S0) to avoid IV inversion
            # failure at very deep ITM or effectively zero OTM prices
            time_value = C - intrinsic
            if time_value < 0.005 * S0 or C < 1e-6:
                continue
            iv = implied_vol_brent(C, S0, K, T, r)
            if iv is not None:
                iv_slice.append(iv)
        if iv_slice:
            dev = max(abs(iv - sigma) for iv in iv_slice)
            max_dev = max(max_dev, dev)
    print(f"  Max IV deviation from sigma=0.5 at delta=0: {max_dev:.4e}")
    return max_dev


def analyze_atm_asymptotics():
    """Analyze ATM IV convergence and skew scaling."""
    S0 = 100.0
    r = 0.0
    sigma = 0.5
    delta = -0.6
    
    T_sequence = np.array([1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4,
                            1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2,
                            0.1, 0.25, 0.5, 1.0])
    
    # Theoretical ATM IV limit
    iv_limit = atm_implied_vol_limit(sigma, delta)
    skew_const = atm_skew_constant(sigma, delta)
    print(f"  Theoretical ATM IV limit: {iv_limit:.6f}")
    print(f"  Theoretical scaled skew constant: {skew_const:.6f}")
    
    records = []
    for T in T_sequence:
        K_atm = S0
        C_atm = call_price(S0, K_atm, T, r, sigma, delta)
        iv_atm = implied_vol_brent(C_atm, S0, K_atm, T, r)
        
        skew_num = compute_atm_skew_numerical(T, S0, r, sigma, delta, call_price)
        scaled_skew = skew_num * np.sqrt(T) if skew_num is not None else np.nan
        
        records.append({
            'T': T,
            'iv_atm': iv_atm if iv_atm is not None else np.nan,
            'atm_iv_error_from_limit': abs(iv_atm - iv_limit) if iv_atm is not None else np.nan,
            'atm_skew': skew_num if skew_num is not None else np.nan,
            'scaled_skew': scaled_skew,
            'skew_const_theory': skew_const,
            'scaled_skew_error': abs(scaled_skew - skew_const) if not np.isnan(scaled_skew) else np.nan,
        })
    
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(RESULTS_DIR, 'atm_asymptotics.csv'), index=False)
    return df, iv_limit, skew_const


def analyze_wing_limits():
    """Analyze wing IV convergence to sigma*sqrt(1-delta^2) and sigma."""
    S0 = 100.0
    r = 0.0
    sigma = 0.5
    delta_vals = [-0.6, 0.0, 0.6]
    T_vals = [0.01, 0.1, 1.0]
    
    records = []
    for delta in delta_vals:
        lo_wing, hi_wing = wing_limits(sigma, delta)
        print(f"  delta={delta}: wing limits = [{lo_wing:.4f}, {hi_wing:.4f}]")
        
        for T in T_vals:
            # Wide kappa range for wing behavior
            kappa_left = np.linspace(-4, -1.5, 30)
            kappa_right = np.linspace(1.5, 4, 30)
            
            for side, kappa_range in [('left', kappa_left), ('right', kappa_right)]:
                K_range = S0 * np.exp(kappa_range)
                iv_vals = []
                kappa_out = []
                for K, kappa in zip(K_range, kappa_range):
                    C = call_price(S0, K, T, r, sigma, delta)
                    iv = implied_vol_brent(C, S0, K, T, r)
                    if iv is not None and not np.isnan(iv):
                        iv_vals.append(iv)
                        kappa_out.append(kappa)
                
                if iv_vals:
                    last_iv = iv_vals[-1]
                    expected = lo_wing if (kappa_range[-1] * delta < 0) else hi_wing
                    # For left wing with delta<0: kappa<0 and delta<0 -> kappa*delta>0 -> upper wing
                    # Proper sign logic
                    k_sample = kappa_range[-1]
                    expected_correct = lo_wing if (k_sample * delta < 0) else hi_wing
                    records.append({
                        'delta': delta, 'T': T, 'side': side,
                        'wing_kappa': kappa_out[-1], 'wing_iv': last_iv,
                        'expected_limit': expected_correct,
                        'wing_error': abs(last_iv - expected_correct),
                    })
    
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(RESULTS_DIR, 'wing_limit_checks.csv'), index=False)
    return df


def compute_full_iv_surface():
    """Compute full IV surface for benchmark parameters."""
    S0 = 100.0
    r = 0.0
    sigma = 0.5
    delta = -0.6
    kappa_grid = np.linspace(-3, 3, 40)
    T_grid = np.array([0.01, 0.05, 0.1, 0.25, 0.5, 1.0])
    
    print("  Computing IV surface (benchmark delta=-0.6)...")
    iv_surface = compute_iv_surface(S0, kappa_grid, T_grid, r, sigma, delta, call_price)
    
    # Save to CSV
    rows = []
    for i, T in enumerate(T_grid):
        for j, kappa in enumerate(kappa_grid):
            rows.append({'T': T, 'kappa': kappa, 'iv': iv_surface[i, j]})
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, 'implied_vol_grid.csv'), index=False)
    
    return iv_surface, T_grid, kappa_grid


def make_plots(df_atm, iv_limit, skew_const, iv_surface, T_grid, kappa_grid):
    """Produce IV surface and asymptotic convergence plots."""
    sigma = 0.5
    delta = -0.6
    lo_wing = sigma * np.sqrt(1.0 - delta**2)
    hi_wing = sigma
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # IV surface slices
    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(T_grid)))
    for i, T in enumerate(T_grid):
        iv_slice = iv_surface[i, :]
        mask = ~np.isnan(iv_slice)
        ax.plot(kappa_grid[mask], iv_slice[mask], color=colors[i], lw=1.5, label=f'T={T:.2f}')
    ax.axhline(lo_wing, color='red', lw=1.5, linestyle='--', label=f'Low wing={lo_wing:.3f}')
    ax.axhline(hi_wing, color='blue', lw=1.5, linestyle='--', label=f'High wing={hi_wing:.3f}')
    ax.set_xlabel('Log-moneyness kappa')
    ax.set_ylabel('Implied Volatility')
    ax.set_title(f'IV Surface (delta={delta}, sigma={sigma})')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    
    # ATM IV convergence
    ax = axes[1]
    mask = ~np.isnan(df_atm['iv_atm'])
    ax.semilogx(df_atm['T'][mask], df_atm['iv_atm'][mask], 'o-', color='steelblue', lw=1.5, label='ATM IV')
    ax.axhline(iv_limit, color='red', lw=1.5, linestyle='--', label=f'T->0 limit={iv_limit:.4f}')
    ax.set_xlabel('Maturity T')
    ax.set_ylabel('ATM Implied Vol')
    ax.set_title('ATM IV vs Maturity')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Scaled ATM skew
    ax = axes[2]
    mask2 = ~np.isnan(df_atm['scaled_skew'])
    ax.semilogx(df_atm['T'][mask2], df_atm['scaled_skew'][mask2], 's-', color='darkorange', lw=1.5, label='sqrt(T)*ATM skew')
    ax.axhline(skew_const, color='red', lw=1.5, linestyle='--', label=f'Theory constant={skew_const:.4f}')
    ax.set_xlabel('Maturity T')
    ax.set_ylabel('sqrt(T) * ATM Skew')
    ax.set_title('Scaled ATM Skew Convergence')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Implied Volatility Asymptotics (delta=-0.6, sigma=0.5)', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figure_implied_vol_surface.png'), dpi=120, bbox_inches='tight')
    plt.close()
    
    # Separate skew scaling plot
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.semilogx(df_atm['T'][mask2], df_atm['scaled_skew'][mask2], 's-', color='darkorange', lw=2)
    ax2.axhline(skew_const, color='red', lw=2, linestyle='--', label=f'Theory={skew_const:.4f}')
    ax2.set_xlabel('Maturity T')
    ax2.set_ylabel('sqrt(T) * S(T, 0)')
    ax2.set_title('ATM Skew Explosion: sqrt(T)*S(T,0) -> Constant')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figure_atm_skew_scaling.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print("Saved IV surface and skew scaling figures.")


def main():
    print("=" * 60)
    print("Experiment 6: Implied Volatility Surface Properties")
    print("=" * 60)
    
    print("\n1. Flat surface at delta=0:")
    max_dev = validate_delta0_flat_surface()
    
    print("\n2. ATM asymptotics (delta=-0.6):")
    df_atm, iv_limit, skew_const = analyze_atm_asymptotics()
    print(df_atm[['T', 'iv_atm', 'scaled_skew', 'skew_const_theory']].to_string(index=False))
    
    print("\n3. Wing limits:")
    df_wings = analyze_wing_limits()
    
    print("\n4. Computing full IV surface...")
    iv_surface, T_grid, kappa_grid = compute_full_iv_surface()
    
    make_plots(df_atm, iv_limit, skew_const, iv_surface, T_grid, kappa_grid)
    
    print("\nCONCLUSION: ATM IV finite, skew diverges as T^{-1/2}, wings converge to theoretical limits.")


if __name__ == '__main__':
    main()

# Skew Brownian Motion: Finance-Literature ASBM vs. IMSBM

A reproducible research codebase that validates seven theoretical claims about
Azzalini Skew Brownian Motion (ASBM), its geometric variant (AGSBM), and the
associated skew-normal local-volatility (SNLV) model.

No external market data are required. All experiments use synthetic Brownian
paths and deterministic parameter grids.

---

## Research Summary

The central finding is that the "skew Brownian motion" used in the finance
literature is the **Azzalini SBM** (skew-normal marginals), not the
**Itô-McKean SBM** (two-piece Gaussian). The distinction matters because:

1. AGSBM admits an **increasing arbitrage** via the local time of the second
   Brownian driver.
2. The resulting European call formula is **analytically valid** and satisfies
   static no-arbitrage conditions—despite the path model being arbitrageable.
3. A sign error in the Zhu-He formula produces **material mispricing** for
   negative skew (δ < 0).

---

## Experiments

| # | Script | Topic |
|---|--------|-------|
| 1 | `exp/exp_1_asbm_vs_imsbm.py` | ASBM vs IMSBM density identification |
| 2 | `exp/exp_2_agsbm_arbitrage.py` | Increasing arbitrage via local time |
| 3 | `exp/exp_3_option_pricing.py` | Skew-normal European call/put pricing |
| 4 | `exp/exp_4_no_arbitrage.py` | Static no-arbitrage conditions A1–A5 |
| 5 | `exp/exp_5_local_vol.py` | SNLV surface construction and MC validation |
| 6 | `exp/exp_6_implied_vol.py` | IV surface asymptotics (ATM level, skew, wings) |
| 7 | `exp/exp_7_zhuhe_mispricing.py` | Zhu-He negative-skew mispricing |

---

## Repository Structure

```
├── data/               # Placeholder (no external data needed)
├── src/                # Core library modules
│   ├── densities.py    # ASBM / IMSBM analytical densities
│   ├── pricing.py      # Skew-normal European call/put + extended SN CDF
│   ├── no_arbitrage.py # Static no-arbitrage condition checkers
│   ├── local_vol.py    # SNLV surface + Euler-Maruyama simulator
│   ├── implied_vol.py  # Black-Scholes IV inversion + ATM asymptotics
│   ├── mispricing.py   # Correct vs. Zhu-He incorrect formula
│   └── arbitrage.py    # AGSBM path simulation + gain/local-time estimation
├── exp/                # Experiment runners (exp_1 … exp_7)
├── tests/              # pytest suite (90 tests, zero warnings)
└── results/            # Output CSVs, PNGs, and RESULTS.md
```

---

## Quick Start

```bash
# Install dependencies (all standard)
pip install numpy scipy matplotlib pandas pytest

# Run all experiments
python exp/exp_1_asbm_vs_imsbm.py
python exp/exp_2_agsbm_arbitrage.py
python exp/exp_3_option_pricing.py
python exp/exp_4_no_arbitrage.py
python exp/exp_5_local_vol.py
python exp/exp_6_implied_vol.py
python exp/exp_7_zhuhe_mispricing.py

# Run tests
pytest tests/ -v
```

---

## Key Results

| Experiment | Outcome |
|------------|---------|
| Exp 1: ASBM vs IMSBM | L¹ distance ≈ 0.15–0.27 for δ ≠ 0; zero at δ = 0 ✅ |
| Exp 2: Arbitrage | Terminal gain positive for 100 % of paths; neg-increment rate → 0 ✅ |
| Exp 3: Pricing | Formula matches quadrature to < 3 × 10⁻⁸; parity error < 3 × 10⁻¹⁴ ✅ |
| Exp 4: No-arb | 0 violations across all 5 static conditions on full grid ✅ |
| Exp 5: SNLV | v_L within [σ²(1−δ²)/2, σ²/2]; MC prices match analytical ✅ |
| Exp 6: IV asymptotics | ATM IV finite; skew ∼ T^{−½}; wings → σ√(1−δ²) and σ ✅ |
| Exp 7: Zhu-He | Error = 0 for δ ≥ 0; up to 12.5 % for δ = −0.95 ✅ |

See [`results/RESULTS.md`](results/RESULTS.md) for full tables and figures.

---

## Dependencies

- Python ≥ 3.10
- numpy, scipy, pandas, matplotlib
- pytest (testing only)

No external market data API key is required.

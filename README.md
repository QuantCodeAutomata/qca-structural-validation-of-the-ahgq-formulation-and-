# AHGQ Heston Structural Validation

Python implementation of four analytical/numerical experiments validating the
Affine-Holonomy-Geometric-Quadratic (AHGQ) formulation of the Heston stochastic
volatility model. The experiments cover symbolic operator algebra, projective
linearisation of the Riccati flow, Mellin-projective European call pricing, and
the Black-Scholes limiting-case reduction.

## Structure

```
.
├── src/                        # Core library modules
│   ├── heston_ahgq.py          # Exp 1: symbol decomposition, symplectic transport
│   ├── closed_forms.py         # Exp 2: D_cf, A_cf, d_q, E_tau closed forms
│   ├── riccati_projective.py   # Exp 2: projective linearisation A_R / M_R
│   ├── branch_tracking.py      # Exp 2–3: continuous sqrt and log branches
│   ├── benchmark_heston.py     # Exp 3: QuantLib semi-analytic benchmark
│   ├── mellin_pricing.py       # Exp 3: Mellin-projective call integral
│   ├── black_scholes_benchmark.py # Exp 4: Black-Scholes closed form
│   └── bs_reduction.py         # Exp 4: reduced affine decomposition, BS limit
├── exp/                        # Experiment runner scripts
│   ├── run_exp1.py
│   ├── run_exp2.py
│   ├── run_exp3.py
│   └── run_exp4.py
├── tests/                      # pytest test suite (139 tests)
│   ├── test_exp1.py
│   ├── test_exp2.py
│   ├── test_exp3.py
│   └── test_exp4.py
├── results/                    # Output artefacts
│   └── RESULTS.md
├── data/                       # (no market data — all inputs are synthetic)
└── AGENTS.md
```

## Experiments

| ID | Title |
|----|-------|
| Exp 1 | Structural validation: AHGQ symbol decomposition, symplectic transport, polarisations |
| Exp 2 | Closed-form Riccati, projective linearisation, branch continuity |
| Exp 3 | Mellin-projective European call pricing vs QuantLib Heston benchmark |
| Exp 4 | Black-Scholes reduction via recomputed affine decomposition |

## Baseline Parameters

```python
params = dict(r=0.03, delta=0, kappa=2, theta=0.04,
              sigma_nu=0.35, rho=-0.7, v0=0.04)
S0, K, T = 100, 100, 1.0
```

## Running Experiments

```bash
python exp/run_exp1.py   # structural / algebraic checks
python exp/run_exp2.py   # Riccati closed-form + branch tracking
python exp/run_exp3.py   # pricing replication
python exp/run_exp4.py   # Black-Scholes limit
```

## Running Tests

```bash
pytest tests/ -v
```

All 139 tests pass. No market data or external API calls are required.

## Dependencies

- `numpy`, `scipy`, `sympy` — core numerics and symbolic algebra
- `QuantLib-Python` — Heston semi-analytic benchmark (Exp 3)
- `matplotlib`, `pandas` — visualisation and tabular outputs
- `pytest` — test suite

No `MASSIVE_API_KEY` or other external credentials are needed — all model
inputs are synthetic scalar parameters.

## Results Summary

See [`results/RESULTS.md`](results/RESULTS.md) for complete metric tables,
residual magnitudes, and per-scenario pricing comparisons.

Highlights:
- Symbol decomposition residual: **9.99e-16** (machine precision)
- Symplectic identity error at t = 2: **3.89e-15**
- Mellin-projective vs benchmark max error: **1.28e-05** (T = 10 sweep)
- BS reduction pricing error: **2.32e-12**
- Test suite: **139/139 passing**

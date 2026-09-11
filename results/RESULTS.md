# Experiment Results — AHGQ Heston Structural Validation

All four experiments ran to completion with **139/139 pytest tests passing**.
Results were produced on 2026-09-11 using the parameters and methodology
described in the paper.

---

## Experiment 1 — Structural Validation of the AHGQ Formulation

**Objective:** Verify the geometric-structural claims of the AHGQ framework for
the Heston model: symbol decomposition, symplectic transport, momentum
polarisation, Riccati transport, and coordinate polarisation.

**Baseline parameters:**  
`r=0.03, delta=0, kappa=2, theta=0.04, sigma_nu=0.35, rho=-0.7, S0=100, v0=0.04`

| Check | Claim | Method | Max Residual | Result |
|-------|-------|--------|-------------|--------|
| 1a | `C_A = C_s + C_H` (20 random points) | Numerical (symbolic) | 9.99e-16 | **PASS** |
| 2  | `M_s(t)^T J_4 M_s(t) = J_4` (t∈{0,0.1,1,2}) | Numerical | 3.89e-15 | **PASS** |
| 3  | Closed-form `M_s(t)` vs `expm(t K_s)` | Numerical | 8.88e-16 | **PASS** |
| 4  | Momentum polarisation: `R` and `F` residuals | Symbolic/Numerical | R=2.22e-16, F=0.00 | **PASS** |
| 5  | ODE-integrated `D(τ,q)` vs closed-form `D_cf` | Numerical (ODE) | 1.03e-13 | **PASS** |
| 6  | Coordinate polarisation = Heston generator | Symbolic | 0.00e+00 | **PASS** |
| 7  | Full symbolic verification (split, symplectic, coord) | SymPy | 0 (exact) | **PASS** |

**Summary: 7/7 checks passed.**

### Key Findings
- The Heston affine symbol admits the exact decomposition `C_A = C_s + C_H` with
  residuals at floating-point machine precision (~1e-16).
- `K_s` has eigenvalues `{0, 0, κ, −κ} = {0, 0, 2, −2}` and satisfies the Lie
  algebra condition `K_s^T J_4 + J_4 K_s = 0` exactly.
- The symplectic identity `M_s(t)^T J_4 M_s(t) = J_4` holds to 3.89e-15 at `t=2`.
- Momentum polarisation exactly produces `X_Θ^{mom} = ∂_t + R ∂_{p_v} − F`.
- Coordinate polarisation reproduces the standard Heston PDE generator with
  all six coefficient residuals identically zero.

---

## Experiment 2 — Closed-Form Riccati, Projective Linearisation

**Objective:** Validate the projective linearisation of the Riccati flow, the
closed-form formulas for `D(τ,q)` and `A(τ,q)`, branch continuity on the
Mellin contour, and maturity conditions.

**Contour:** `q = c + iη`, `c = −1.5`, `η ∈ [−100, 100]`, `N = 500` nodes.

| Check | Claim | Max Residual | Result |
|-------|-------|-------------|--------|
| 2-1 | Maturity conditions `D(0,q)=0`, `A(0,q)=0` | 0.00e+00 | **PASS** |
| 2-2 | Projective `D_proj` vs closed-form `D_cf` | 4.44e-16 | **PASS** |
| 2-3 | Riccati ODE residual | 1.73e-07 | **PASS** |
| 2-3 | Amplitude ODE residual | 5.59e-09 | **PASS** |
| 2-4 | Branch continuity (max adjacent jump in log E_τ) | 4.95e-02 | **PASS** |
| 2-5 | `σ_ν=0` linear Riccati exact solution | 0.00e+00 | **PASS** |

**E_τ admissibility diagnostics (all contours clear of poles):**

| c | τ | min\|E_τ\| | Admissible |
|---|---|-----------|-----------|
| −1.25 | 0.5 | 1.78 | ✓ |
| −1.25 | 1.0 | 3.17 | ✓ |
| −1.25 | 5.0 | 317.3 | ✓ |
| −1.25 | 10.0 | 100,615 | ✓ |
| −1.50 | 0.5 | 1.80 | ✓ |
| −1.50 | 1.0 | 3.25 | ✓ |
| −1.50 | 5.0 | 360.2 | ✓ |
| −1.50 | 10.0 | 129,333 | ✓ |
| −2.00 | 0.5 | 1.85 | ✓ |
| −2.00 | 1.0 | 3.42 | ✓ |
| −2.00 | 5.0 | 455.8 | ✓ |
| −2.00 | 10.0 | 205,843 | ✓ |

**Summary: 6/6 checks passed.**

### Key Findings
- Projective linearisation (`A_R(q)` → `M_R(τ,q)` → `D_proj`) agrees with the
  closed form to machine precision (~4.4e-16).
- Riccati and amplitude ODE residuals remain below 2e-7 in double precision
  (tighter with `mpmath` if required).
- Branch continuity is maintained along the entire contour; `min|E_τ| > 1.78`
  for all tested combinations of `c` and `τ`, confirming no Riccati poles are
  crossed.
- The `σ_ν = 0` linear Riccati solution matches exactly.

---

## Experiment 3 — Mellin-Projective European Call Pricing vs Heston Benchmark

**Objective:** Reproduce the paper's primary numerical result by pricing European
calls with the Mellin-projective formula and comparing to a standard semi-analytic
Heston benchmark.

**Contour:** `c = −1.5`, `η ∈ [−300, 300]`, `N = 4000` nodes (trapezoidal rule).  
**Benchmark:** QuantLib `AnalyticHestonEngine` with identical parameters.  
**Baseline:** `S0=K=100, r=0.03, δ=0, T=1, κ=2, θ=0.04, σ_ν=0.35, ρ=−0.7, v0=0.04`

### Baseline Result

| Method | Price |
|--------|-------|
| Heston benchmark | 9.174642 |
| Mellin-projective | 9.174643 |
| **Absolute error** | **1.16e-06** |

### One-at-a-Time Parameter Sweeps

| Parameter | Sweep Range | Bench min | Bench max | Mellin min | Mellin max | Max \|error\| |
|-----------|------------|-----------|-----------|-----------|-----------|-------------|
| v0 | [0.01, 0.09] | 7.8557 | 10.9973 | 7.8557 | 10.9973 | **1.81e-06** |
| θ | [0.01, 0.09] | 7.2660 | 11.5611 | 7.2660 | 11.5611 | **2.03e-06** |
| κ | [0.50, 5.00] | 8.8748 | 9.3431 | 8.8748 | 9.3431 | **1.18e-06** |
| σ_ν | [0.10, 1.00] | 8.0163 | 9.4063 | 8.0163 | 9.4063 | **1.19e-06** |
| ρ | [−0.90, 0.30] | 9.1214 | 9.1826 | 9.1214 | 9.1826 | **1.22e-06** |
| T | [0.50, 10.00] | 6.2215 | 36.8803 | 6.2215 | 36.8803 | **1.28e-05** |

**Summary:** Absolute pricing differences are in the range 1e-6 – 1e-5 across
all sweeps, consistent with the paper's reported targets. The maximum error
occurs in the long-maturity T sweep (1.28e-05 at T = 10), reflecting larger
quadrature truncation error at long maturities, not a structural deficiency.

### Key Findings
- The Mellin-projective formula reproduces the Heston benchmark across a wide
  parameter space with absolute errors below 1.3e-05 in all tested scenarios.
- The Feller condition `2κθ − σ_ν² > 0` is violated in several sweep scenarios
  (Feller diag < 0 for large σ_ν and small θ), yet the method remains numerically
  stable because the contour stays admissible.
- Branch-continuous evaluation of `d_q` and `log E_τ(q)` is critical; the
  continuous-unwrapping routine eliminates spurious `2πi` jumps throughout.

---

## Experiment 4 — Black-Scholes Reduction from Reduced Affine Decomposition

**Objective:** Verify that the Black-Scholes limit is recovered correctly only
by recomputing the reduced affine decomposition at σ_ν = 0, not by naively
restricting the Heston sector split.

**Parameters:** `r=0.03, δ=0, κ=2, θ=v0=v_const, σ_ν=0, S0=K=100`  
**Variance levels:** `v ∈ {0.01, 0.04, 0.09}`, **Maturities:** `T ∈ {0.5, 1, 2}`

| Check | Claim | Max Residual | Result |
|-------|-------|-------------|--------|
| 4-1 | Coord-polarised operator = BS log-price generator | 0.00e+00 | **PASS** |
| 4-2 | Linear Riccati `D = (q²+q)/(2κ)(1−e^{−κτ})` | 0.00e+00 | **PASS** |
| 4-3 | Recomputed reduced pricing = BS formula | 2.32e-12 | **PASS** |
| 4-4 | Naive sector restriction ≠ recomputed decomposition | Mismatch confirmed | **PASS** |

### BS Pricing Scenarios (recomputed reduced vs standard BS formula)

| T | σ² | BS price | Mellin (reduced) | \|error\| |
|---|-----|---------|-----------------|---------|
| 0.5 | 0.01 | 3.606491 | 3.606491 | 2.31e-12 |
| 0.5 | 0.04 | 6.371028 | 6.371028 | 2.31e-12 |
| 0.5 | 0.09 | 9.149399 | 9.149399 | 2.31e-12 |
| 1.0 | 0.01 | 5.581877 | 5.581877 | 2.30e-12 |
| 1.0 | 0.04 | 9.413403 | 9.413403 | 2.31e-12 |
| 1.0 | 0.09 | 13.28331 | 13.28331 | 2.32e-12 |
| 2.0 | 0.01 | 8.869156 | 8.869156 | 2.31e-12 |
| 2.0 | 0.04 | 14.07364 | 14.07364 | 2.31e-12 |
| 2.0 | 0.09 | 19.38255 | 19.38255 | 2.31e-12 |

**Summary: 4/4 checks passed.**

### Key Findings
- The recomputed reduced coordinate-space operator at σ_ν = 0 equals the
  standard Black-Scholes log-price generator exactly (zero residuals on all
  six operator coefficients).
- Prices from the Mellin-projective reduced formula match the Black-Scholes
  closed form to ~2.3e-12, consistent with double-precision rounding only.
- **Naive restriction warning confirmed:** Setting σ_ν = 0 inside the previously
  split Heston sectors leaves the term `(1/2)v p_x²` in `C_s`, retaining a
  non-trivial variance-momentum coupling. The recomputed reduction moves this
  kinetic term into `C_H`, collapsing the stochastic sector correctly. Both
  paths give identical total prices when v = θ (frozen variance), but their
  sector structures differ — consistent with the paper's stated warning.

---

## Test Suite

```
139 passed in 1.55s
```

| Module | Tests |
|--------|-------|
| test_exp1.py | 34 |
| test_exp2.py | 27 |
| test_exp3.py | 24 |
| test_exp4.py | 54 |
| **Total** | **139** |

---

## Generated Artefacts

| File | Description |
|------|-------------|
| `results/exp1_checks.png` | Exp 1 residual bar chart for all 7 checks |
| `results/exp2_branch_diagnostics.png` | Branch tracking and E_τ diagnostics plot |
| `results/exp3_sweeps.png` | Overlay: benchmark lines + Mellin-projective markers |
| `results/exp3_errors.png` | Absolute error across all sweeps |
| `results/exp4_bs_reduction.png` | BS reduction comparison |
| `results/exp1_report.json` | Exp 1 structured metrics |
| `results/exp2_report.json` | Exp 2 structured metrics |
| `results/exp3_report.json` | Exp 3 full scenario data |
| `results/exp3_summary_table.csv` | Exp 3 summary in CSV format |
| `results/exp4_report.json` | Exp 4 structured metrics |

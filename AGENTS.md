# AHGQ Heston Structural Validation — Repository Notes

## Project layout
```
src/    — source modules
tests/  — test files
exp/    — experiment scripts
data/   — data artefacts
results/— output artefacts
```

## src/heston_ahgq.py  (Experiment 1)

Implements geometric-structural validation of the AHGQ formulation for Heston.

### Key mathematical conventions
- State: x = log(S), v = variance; Momentum: p_x, p_v
- `params` dict keys: r, delta, kappa, theta, sigma_nu, rho, S0, v0
- Symbol: C_A = b^T p + x_vec^T B^T p + (1/2) v p^T A_v p - r
  - b = [(r-delta), kappa*theta]^T
  - B = [[0, -1/2], [0, -kappa]], so B^T = [[0,0],[-1/2,-kappa]]
  - A_v = [[1, rho*sigma_nu],[rho*sigma_nu, sigma_nu^2]]
- Split: C_s = -v*(p_x/2 + kappa*p_v), C_H = remainder

### Symplectic generator K_s
- K_s = [[-B, 0],[0, B^T]] ∈ sp(4): K_s^T J_4 + J_4 K_s = 0
- Eigenvalues: {0, 0, kappa, -kappa}
- M_s(t) = exp(t K_s); closed form has a_t=(exp(κt)-1)/(2κ), b_t=(1-exp(-κt))/(2κ)

### Characteristic field functions
- R(p_x, p_v) = ∂C_A/∂v = (p_x²-p_x)/2 + (ρσ_ν p_x - κ)p_v + σ_ν² p_v²/2
- F(p_x, p_v) = C_A|_{x=v=0} = (r-δ)p_x + κθ p_v - r
- Riccati (p_x=-q, p_v=D): dD/dτ = R(-q,D) = σ_ν²D²/2 - (ρσ_ν q+κ)D + (q²+q)/2
- Amplitude: dA/dτ = F(-q,D) = -(r-δ)q + κθ D - r

### All functions accept both numpy arrays and sympy symbols
- Use plain Python arithmetic (**, *, +, -) throughout — works for both
- Symbolic verification uses sp.simplify for exact zero checks

### Dependencies
numpy, scipy.linalg.expm, sympy — all available in the environment

## src/benchmark_heston.py  (Experiment 3)
Standard Heston (1993) semi-analytic European call benchmark via two CFs.
- Uses Gatheral (2006) exp(−d·τ) form for numerical stability
- `heston_char_func(u, tau, x, v, params)` → φ₂(u)  [j=2, b=κ, u_j=−½]
- `heston_price_european_call(S0,K,tau,r,delta,kappa,theta,sigma_nu,rho,v0)` → call price
  - C = S₀·e^{−δτ}·P₁ − K·e^{−rτ}·P₂; integration via scipy.integrate.quad from 1e-6 to u_max
- `heston_price_from_params(params, S0, K, tau)` → convenience wrapper

## src/mellin_pricing.py  (Experiment 3)
AHGQ Mellin-projective call pricing via trapezoidal rule.
- `mellin_call_integrand(eta,c,K,x,v,tau,D_arr,A_arr)` → Re[K^(q+1)/(q(q+1))·exp(−qx+Dv+A)]/(2π)
- `price_mellin_call(S0,K,tau,v,params,c=-1.5,eta_max=200,N=2000)` → (price, diag_dict)
  - diag_dict keys: min_abs_E, max_jump, contour_valid, N_used, eta_max_used, c_used
- `check_contour_admissibility(params,tau,c,eta_max,N=500)` → (bool, min|E_τ|)
- `run_baseline_scenario(params,S0,K,tau)` → dict with mellin_price, benchmark_price, abs_error, feller_diag, diagnostics
- `parameter_sweep(sweep_param,sweep_values,base_params,...)` → dict with lists
  - sweep_param ∈ {'v0','theta','kappa','sigma_nu','rho','T'}; 'T' sweeps tau
  - Imports: from branch_tracking, from closed_forms, from benchmark_heston

### Key numerical notes (Experiment 3)
- Integrand peaks sharply at η=0; N=2000 gives ~1.4e-5 error vs benchmark
- N=1000 gives ~4e-2 error (too coarse for the peak region near η=0)
- Feller diagnostic: 2κθ − σ_ν²  (positive ↔ variance stays positive a.s.)
- contour_valid threshold: min|E_τ| > 0.05

---

## src/closed_forms.py  (Experiment 2)

Closed-form Riccati solutions for the Heston affine ODE system.

### params dict keys
`kappa`, `theta`, `sigma_nu`, `rho`, `r`, `delta`
(all real floats; functions handle complex q throughout)

### Key quantities
```
β     = κ + ρ·σ_ν·q
d_q   = sqrt(β² − σ_ν²·(q²+q))        # principal branch; use branch_tracking for contours
E_τ   = cosh(d_q·τ/2) + (β/d_q)·sinh(d_q·τ/2)   # invariant under d_q → -d_q
D_cf  = (q²+q)·sinh(d_q·τ/2) / (d_q·E_τ)
A_cf  = −[(r−δ)q+r]τ + κθβ/σ²·τ − (2κθ/σ²)·log(E_τ)
```

### Degenerate cases
- `abs(d_q) < 1e-10`: use l'Hôpital limits `sinh(x)/x → 1`, `cosh(x) → 1`
- `sigma_nu = 0`: Riccati linearises; use `sigma_nu_zero_reduction()`

### Complex-step note for verify functions
Use `(f(τ+ih) − f(τ)) / (ih)` (divide by `ih`), NOT `Im(f(τ+ih))/h`.
The latter only recovers `Re(f')` and gives large spurious residuals for complex q.

---

## src/branch_tracking.py  (Experiment 2)

Branch-consistent evaluation of d_q and log(E_τ) along a vertical Bromwich contour.

### Design
- E_τ and D_cf are **branch-independent** of d_q (proved via cosh/sinh parity).
- Only `log(E_τ)` accumulates branch winding as q moves up the contour.
- `continuous_sqrt`: anchors at N//2, propagates by nearest-neighbour selection.
- `continuous_log`: anchors at N//2 (principal log), adjusts by `round(Δ.imag/(2π))`.
- `build_contour(c, eta_max, N)`: returns `c + 1j*linspace(-eta_max, eta_max, N)`.

### Diagnostics from compute_contour_dq_and_logE
- `min_abs_E`: min |E_τ| along contour — small means near Riccati pole.
- `max_adjacent_jump_logE`: max adjacent |ΔlogE| after continuous unwrapping —
  large means nodes may be too coarse near a branch cut.

---

## src/bs_reduction.py  (Experiment 4)

Black-Scholes reduction: recovering BS from the sigma_nu=0 Heston limit via
RECOMPUTED (not naively-restricted) affine sector decomposition.

### Key conventions
- Mellin variable q on contour Re(q) = c = -1.5 (left of poles at q=0, q=-1)
- Pricing kernel ansatz: exp(-q*x + A(tau,q) + D(tau,q)*v)
- Mellin integrand: K^{q+1} / (q*(q+1)) * exp(-q*x0 + A_BS(tau,q))

### Sigma_nu=0 ODE system (from applying generator to kernel)
```
dD/dtau = (q^2+q)/2 - kappa*D,   D(0)=0
dA/dtau = -(r-delta)*q + kappa*theta*D - r,   A(0)=0
```
D_linear(tau,q) = (q^2+q)/(2*kappa) * (1 - exp(-kappa*tau))
A_reduced(tau,q) = [-(r-delta)*q - r]*tau + theta*(q^2+q)/2 * [tau - (1-exp(-kappa*tau))/kappa]

### Critical identity: A_reduced + D_linear*theta == A_BS  (when v=theta)
A_BS(tau,q) = [-(r-delta)*q - r + v*(q^2+q)/2]*tau   [pure BS formula, D=0]

### Sector decomposition (recomputed vs naive restriction)
Full sigma_nu=0 symbol:
  C_A = (r-delta)*p_x + kappa*theta*p_v - r - v*(p_x/2 + kappa*p_v) + (v/2)*p_x^2

Recomputed split (paper's approach):
  C_H_red = (r-delta)*p_x + kappa*theta*p_v - r + (v/2)*p_x^2   [(v/2)*p_x^2 in H]
  C_s_red = -v*(p_x/2 + kappa*p_v)                               [linear in momenta only]

Naive sigma_nu=0 restriction (wrong):
  C_H_naive = (r-delta)*p_x + kappa*theta*p_v - r                [unchanged]
  C_s_naive = v*[(1/2)*p_x^2 - (1/2)*p_x - kappa*p_v]           [(v/2)*p_x^2 trapped in s]

Mismatch: C_s_naive - C_s_red = (1/2)*v*p_x^2  (kinetic term displaced between sectors)
Both decompositions sum to the same C_A and yield identical D/A ODEs.
The structural difference: naive keeps D!=0 (active stochastic sector); recomputed
allows D=0 (v-sector eliminated, frozen variance).

### Mellin pricing — conjugate symmetry trick
Since all parameters are real, Re[integrand(-eta)] = Re[integrand(eta)].
Integrate only over [0, eta_max] with N points (spacing = eta_max/(N-1))
and multiply by 2 — this HALVES the effective spacing vs the naive symmetric
grid, achieving ~4x better accuracy for the same N.
With N=2000, eta_max=200: effective spacing = 0.1001, error ~2e-12 (machine precision).

### Coordinate generator (sigma_nu=0, v frozen at theta)
L_BS = (r-delta-v/2)*d_x + (v/2)*d_xx - r   [no d_v term]
coeff_dv_heston = kappa*(theta-v): nonzero for general v, but = 0 when v=theta.
Returns `no_partial_v = True` (sympy Eq object), confirming structural absence.

---

## src/black_scholes_benchmark.py  (Experiment 4)

Standard BS closed-form and comparison harness.

### black_scholes_call(S0, K, tau, r, delta, sigma)
d1 = (log(S0/K) + (r-delta + sigma^2/2)*tau) / (sigma*sqrt(tau))
d2 = d1 - sigma*sqrt(tau)
C = S0*exp(-delta*tau)*N(d1) - K*exp(-r*tau)*N(d2)

### compare_bs_methods defaults
taus = [0.25, 0.5, 1.0, 2.0];  sigmas_sq = [0.04, 0.09, 0.16]  (12 scenarios)
Confirmed max_abs_error < 1e-10 (machine precision) for ATM calls (S0=K=100).


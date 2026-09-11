"""
Experiment 3 — AHGQ Mellin-Projective Call Pricing
====================================================
Prices European calls via the Mellin-Barnes inversion of the AHGQ
pricing kernel, using the closed-form D(τ,q) and A(τ,q) from Experiment 1
together with the branch-tracking infrastructure from Experiment 2.

Mellin-projective call formula
-------------------------------
For the vertical contour q = c + iη  (c < −1, η ∈ [−η_max, η_max]):

    C_call = (1/2π) ∫_{−η_max}^{η_max}
              [ K^(q+1) / (q(q+1)) ]
              · exp[ −q·x + D(τ,q)·v + A(τ,q) ] dη

where

    x = log S₀,   v = V₀  (initial variance)

    D(τ,q) = Riccati closed form  (from closed_forms.py)
    A(τ,q) = amplitude closed form (from closed_forms.py)

The branch of log(E_τ(q)) inside A is tracked continuously along the
contour by the ``branch_tracking`` module (``continuous_log`` / ``continuous_sqrt``).

Contour admissibility
---------------------
The contour is admissible iff E_τ(q) ≠ 0 for all q on the contour.
Diagnostics returned by ``price_mellin_call`` include
  min_abs_E  = min_{η} |E_τ(c+iη)|
  max_jump   = max adjacent |Δ log E_τ|  (branch-tracking residual)
  contour_valid : bool  (min_abs_E > 0.05)

Conventions match heston_ahgq.py
---------------------------------
Momentum  p_x = −q,   Mellin variable q = c + iη.
dD/dτ = (σ_ν²/2)D² − (κ + ρσ_ν q)D + (q²+q)/2,   D(0)=0
dA/dτ = −(r−δ)q + κθ D − r,                         A(0)=0
"""

import numpy as np
from typing import Dict, Tuple, Optional

from branch_tracking import D_and_A_on_contour, build_contour
from closed_forms import E_tau
from benchmark_heston import heston_price_from_params


# ---------------------------------------------------------------------------
# Core integrand
# ---------------------------------------------------------------------------

def mellin_call_integrand(
    eta: np.ndarray,
    c: float,
    K: float,
    x: float,
    v: float,
    tau: float,
    D_arr: Optional[np.ndarray] = None,
    A_arr: Optional[np.ndarray] = None,
    params: Optional[Dict] = None,
) -> np.ndarray:
    """Complex Mellin-projective call integrand evaluated on the eta grid.

    f(η) = (1/2π) · K^(c+iη+1) / [(c+iη)(c+iη+1)]
               · exp[−(c+iη)·x + D(τ,c+iη)·v + A(τ,c+iη)]

    Supports two calling conventions:
    - Provide pre-computed ``D_arr`` and ``A_arr`` arrays (preferred for
      performance when pricing many strikes).
    - Provide ``params`` dict (D and A are computed internally via
      branch-tracking along the contour; convenient for testing).

    Parameters
    ----------
    eta : float ndarray, shape (N,)
        Imaginary-part grid for q = c + iη.
    c : float
        Real part of contour (must satisfy c < −1).
    K : float
        Strike price.
    x : float
        log S₀ — initial log-price.
    v : float
        V₀ — initial variance.
    tau : float
        Time to maturity.
    D_arr : complex ndarray, shape (N,), optional
        Pre-computed D(τ, c+iη) values.
    A_arr : complex ndarray, shape (N,), optional
        Pre-computed A(τ, c+iη) values.
    params : dict, optional
        Heston parameters; used to compute D and A when arrays are not supplied.

    Returns
    -------
    complex ndarray, shape (N,)
        Full complex integrand f(η) at each grid point.
    """
    if D_arr is None or A_arr is None:
        if params is None:
            raise ValueError("Either (D_arr, A_arr) or params must be supplied.")
        contour = c + 1j * np.asarray(eta, dtype=float)
        D_arr, A_arr, *_ = D_and_A_on_contour(contour, tau, params)

    q = c + 1j * np.asarray(eta, dtype=float)
    log_K = np.log(K)
    exponent = (q + 1.0) * log_K - q * x + D_arr * v + A_arr
    integrand_complex = np.exp(exponent) / (q * (q + 1.0))
    # Return full complex array (caller can take Re or abs as needed)
    return integrand_complex / (2.0 * np.pi)



def price_mellin_call(
    params: Dict,
    S0: float = 100.0,
    K: float = 100.0,
    tau: float = 1.0,
    c: float = -1.5,
    eta_max: float = 200.0,
    N: int = 2000,
) -> float:
    """Price European call via Mellin-projective inversion (trapezoidal rule).

    C_call = (1/2pi) integral_{-eta_max}^{eta_max}
              [K^(c+i*eta+1)/((c+i*eta)(c+i*eta+1))]
              * exp[-(c+i*eta)*x + D(tau,c+i*eta)*v + A(tau,c+i*eta)] d_eta

    Initial variance v is taken from params['v0'].

    Parameters
    ----------
    params : dict     Heston parameter dictionary (must contain 'v0').
    S0 : float        Initial stock price (default 100).
    K : float         Strike (default 100).
    tau : float       Time to maturity (default 1.0).
    c : float         Contour real part (default -1.5; must be < -1).
    eta_max : float   Half-width of eta integration range (default 200).
    N : int           Number of trapezoidal nodes (default 2000).

    Returns
    -------
    float
        European call price.
    """
    v = params['v0']
    x = np.log(S0)
    eta = np.linspace(-eta_max, eta_max, N)
    contour = build_contour(c, eta_max, N)

    D_arr, A_arr, _dq, _logE, _min_abs_E, _max_jump = D_and_A_on_contour(
        contour, tau, params
    )

    integrand = mellin_call_integrand(eta, c, K, x, v, tau, D_arr, A_arr)
    return float(np.trapz(np.real(integrand), eta))


# ---------------------------------------------------------------------------
# Contour admissibility check
# ---------------------------------------------------------------------------

def check_contour_admissibility(
    c: float,
    eta_max: float,
    N: int,
    tau: float,
    params: Dict,
) -> Dict:
    """Check that E_tau(q) stays away from zero on the contour q = c + i*eta.

    A zero of E_tau on the contour creates a pole in D(tau,q) and a branch
    cut in A(tau,q), violating the admissibility condition.

    Parameters
    ----------
    c : float       Contour real part.
    eta_max : float Half-width of eta grid.
    N : int         Number of probe points.
    tau : float     Time to maturity.
    params : dict   Heston parameter dictionary.

    Returns
    -------
    dict with keys:
        admissible    : bool  -- True if min |E_tau| > 0.05 on the contour.
        min_abs_E_tau : float -- minimum |E_tau(c + i*eta)| over the probe grid.
    """
    contour = build_contour(c, eta_max, N)
    E_arr = np.array([E_tau(tau, q, params) for q in contour], dtype=complex)
    min_abs_E = float(np.min(np.abs(E_arr)))
    return {
        'admissible': bool(min_abs_E > 0.05),
        'min_abs_E_tau': min_abs_E,
    }


# ---------------------------------------------------------------------------
# Baseline scenario
# ---------------------------------------------------------------------------

def run_baseline_scenario(
    params: Dict,
    S0: float = 100.0,
    K: float = 100.0,
    tau: float = 1.0,
    c: float = -1.5,
    eta_max: float = 200.0,
    N: int = 2000,
) -> Dict:
    """Run baseline at-the-money Mellin pricing and return results.

    Parameters
    ----------
    params : dict   Heston parameters (including 'v0' for initial variance).
    S0 : float      Initial stock price (default 100).
    K : float       Strike (default 100, ATM).
    tau : float     Time to maturity in years (default 1.0).
    c : float       Contour real part (default -1.5).
    eta_max : float Integration half-range (default 200).
    N : int         Trapezoidal nodes (default 2000).

    Returns
    -------
    dict with keys:
        mellin_price    : float
        benchmark_price : float
        abs_error       : float
        feller_diag     : float  (2*kappa*theta - sigma_nu^2)
    """
    mellin_price = price_mellin_call(params, S0, K, tau, c, eta_max, N)
    benchmark_price = heston_price_from_params(params, S0, K, tau)
    feller_diag = 2.0 * params['kappa'] * params['theta'] - params['sigma_nu']**2

    return {
        'mellin_price': mellin_price,
        'benchmark_price': benchmark_price,
        'abs_error': abs(mellin_price - benchmark_price),
        'feller_diag': feller_diag,
    }


# ---------------------------------------------------------------------------
# Parameter sweep
# ---------------------------------------------------------------------------

def parameter_sweep(
    params: Dict,
    sweep_param: str,
    sweep_values,
    S0: float = 100.0,
    K: float = 100.0,
    tau_base: float = 1.0,
    c: float = -1.5,
    eta_max: float = 200.0,
    N: int = 2000,
):
    """One-at-a-time parameter sweep comparing Mellin vs. Heston benchmark.

    Parameters
    ----------
    params : dict
        Baseline Heston parameter dictionary (not modified in place).
    sweep_param : str
        Parameter to vary: 'v0', 'theta', 'kappa', 'sigma_nu', 'rho', or 'T'.
        For 'T', tau is set to the swept value; otherwise the named key is
        updated and tau is held at tau_base.
    sweep_values : sequence of float
        Values of the parameter to evaluate.
    S0 : float          Initial stock price (default 100).
    K : float           Strike (default 100).
    tau_base : float    Base time to maturity when sweep_param != 'T'.
    c : float           Contour real part for Mellin inversion (default -1.5).
    eta_max : float     Integration half-range (default 200).
    N : int             Trapezoidal nodes (default 2000).

    Returns
    -------
    list of dict, one per sweep point, each with keys:
        param_value     : float
        mellin_price    : float
        benchmark_price : float
        abs_error       : float
        feller_diag     : float
    """
    rows = []

    for val in sweep_values:
        p = dict(params)
        tau = tau_base

        if sweep_param == 'T':
            tau = float(val)
        else:
            p[sweep_param] = float(val)

        mellin_p = price_mellin_call(p, S0, K, tau, c, eta_max, N)
        bench_p = heston_price_from_params(p, S0, K, tau)
        feller = 2.0 * p['kappa'] * p['theta'] - p['sigma_nu']**2

        rows.append({
            'param_value': float(val),
            'mellin_price': mellin_p,
            'benchmark_price': bench_p,
            'abs_error': abs(mellin_p - bench_p),
            'feller_diag': feller,
        })

    return rows

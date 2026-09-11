"""
Experiment 3 — Standard Heston Semi-Analytic Benchmark
=======================================================
Implements the Heston (1993) European call price via two characteristic
functions phi_1 and phi_2, using the numerically stable Gatheral (2006)
"second form" (exp(−d·τ) throughout) to avoid large-exponential overflow.

Mathematical summary
--------------------
For j = 1, 2 define:
    b_1 = κ − ρσ_ν,  b_2 = κ
    u_1 = 1/2,        u_2 = −1/2

    ξ_j      = b_j − ρσ_ν·iu
    d_j      = sqrt(ξ_j² + σ_ν²·(u² − 2u_j·iu))
    g_j      = (ξ_j − d_j) / (ξ_j + d_j)
    E_j(τ)  = 1 − g_j·exp(−d_j·τ)
    C_j      = (r−δ)·iu·τ + (κθ/σ_ν²)·[(ξ_j−d_j)τ − 2·log(E_j(τ)/(1−g_j))]
    D_j      = (ξ_j − d_j)/σ_ν² · (1 − exp(−d_j·τ)) / E_j(τ)
    φ_j(u)  = exp(C_j + D_j·v + iu·x)

    P_j = 1/2 + (1/π) ∫₀^∞ Re[e^{−iu·log K} · φ_j(u) / (iu)] du

    C_call = S₀·e^{−δτ}·P₁ − K·e^{−rτ}·P₂

Notes
-----
- exp(−d·τ) form avoids overflow when Re(d)·τ is large.
- scipy.integrate.quad provides adaptive Gaussian quadrature.
- At u → 0⁺ the integrand Re[e^{−iu logK}·φ_j/(iu)] has a removable
  singularity; quad's adaptive algorithm handles it correctly.
"""

import numpy as np
from scipy.integrate import quad
from typing import Dict, Optional


# ---------------------------------------------------------------------------
# Internal: single-j characteristic function
# ---------------------------------------------------------------------------

def _phi_j(
    u: np.ndarray,
    tau: float,
    x: float,
    v: float,
    params: Dict,
    b: float,
    uj: float,
) -> np.ndarray:
    """Gatheral-form Heston CF phi_j for Fourier variable u (real or complex).

    Uses the exp(−d·τ) convention to avoid exponential overflow.

    Parameters
    ----------
    u : float or ndarray
        Fourier variable (real for standard use).
    tau : float
        Time to maturity.
    x : float
        log(S0).
    v : float
        Current variance V_0.
    params : dict
        Heston parameter dictionary.
    b : float
        b_j parameter (b1 = κ−ρσ_ν, b2 = κ).
    uj : float
        u_j parameter (u1 = 1/2, u2 = −1/2).

    Returns
    -------
    complex ndarray or complex scalar
        phi_j(u).
    """
    r = params['r']
    delta = params['delta']
    kappa = params['kappa']
    theta = params['theta']
    sigma_nu = params['sigma_nu']
    rho = params['rho']

    iu = 1j * u
    xi = b - rho * sigma_nu * iu                              # ξ_j
    d = np.sqrt(xi**2 + sigma_nu**2 * (u**2 - 2.0 * uj * iu))  # d_j

    g = (xi - d) / (xi + d)
    exp_neg_d_tau = np.exp(-d * tau)
    E = 1.0 - g * exp_neg_d_tau                              # E_j(τ)
    E0 = 1.0 - g                                             # E_j(0) = 1 − g_j

    C = (
        (r - delta) * iu * tau
        + (kappa * theta / sigma_nu**2)
        * ((xi - d) * tau - 2.0 * (np.log(E) - np.log(E0)))
    )
    D = (xi - d) / sigma_nu**2 * (1.0 - exp_neg_d_tau) / E

    return np.exp(C + D * v + iu * x)


# ---------------------------------------------------------------------------
# Public: Heston characteristic function (phi_2 convention)
# ---------------------------------------------------------------------------

def heston_char_func(
    u: complex, tau: float, x: float, v: float, params: Dict
) -> complex:
    """Heston (1993) characteristic function φ(u) = E[exp(iu X_T) | x, v].

    Implements the risk-neutral CF (j = 2 convention):
        b = κ,  u_j = −1/2

    Uses the Gatheral (2006) exp(−d·τ) "second form" for numerical stability.

    Parameters
    ----------
    u : complex
        Fourier variable.
    tau : float
        Time to maturity.
    x : float
        log(S0) — initial log-price.
    v : float
        V_0 — initial variance.
    params : dict
        Keys: r, delta, kappa, theta, sigma_nu, rho.

    Returns
    -------
    complex
        φ(u) = exp(C_2 + D_2·v + iu·x).
    """
    kappa = params['kappa']
    return _phi_j(u, tau, x, v, params, b=kappa, uj=-0.5)


# ---------------------------------------------------------------------------
# European call price via two-CF formula
# ---------------------------------------------------------------------------

def heston_price_european_call(
    S0: float, K: float, tau: float, r: float, delta: float,
    kappa: float, theta: float, sigma_nu: float, rho: float, v0: float,
    N_quad: int = 1000, u_max: float = 500.0,
) -> float:
    """Price European call using the Heston (1993) semi-analytic formula.

    C = S₀·e^{−δτ}·P₁ − K·e^{−rτ}·P₂

    where

        P_j = 1/2 + (1/π) ∫₀^{u_max} Re[e^{−iu log K} · φ_j(u) / (iu)] du

    Integration via scipy.integrate.quad (adaptive Gaussian quadrature).
    The integrand at u = 0 is treated as its removable limit.

    Parameters
    ----------
    S0 : float        Initial stock price.
    K : float         Strike price.
    tau : float       Time to maturity.
    r : float         Risk-free rate.
    delta : float     Continuous dividend yield.
    kappa : float     Mean-reversion speed.
    theta : float     Long-run variance.
    sigma_nu : float  Vol-of-vol.
    rho : float       Correlation.
    v0 : float        Initial variance.
    N_quad : int      Max subintervals for quad (default 1000).
    u_max : float     Upper integration limit (default 500).

    Returns
    -------
    float
        European call price.
    """
    params = dict(r=r, delta=delta, kappa=kappa, theta=theta,
                  sigma_nu=sigma_nu, rho=rho)
    x = np.log(S0)
    log_K = np.log(K)

    b1 = kappa - rho * sigma_nu
    b2 = kappa

    def integrand_j(u, b, uj):
        phi = _phi_j(u, tau, x, v0, params, b=b, uj=uj)
        val = np.exp(-1j * u * log_K) * phi / (1j * u)
        return float(np.real(val))

    P1, _ = quad(integrand_j, 1e-6, u_max, args=(b1, 0.5),
                 limit=N_quad, epsabs=1e-9, epsrel=1e-9)
    P2, _ = quad(integrand_j, 1e-6, u_max, args=(b2, -0.5),
                 limit=N_quad, epsabs=1e-9, epsrel=1e-9)

    P1 = 0.5 + P1 / np.pi
    P2 = 0.5 + P2 / np.pi

    return S0 * np.exp(-delta * tau) * P1 - K * np.exp(-r * tau) * P2


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def heston_price_from_params(params: Dict, S0: float, K: float, tau: float) -> float:
    """Price European call extracting all Heston parameters from params dict.

    Parameters
    ----------
    params : dict
        Keys: r, delta, kappa, theta, sigma_nu, rho, v0.
    S0 : float  Initial stock price.
    K : float   Strike.
    tau : float Time to maturity.

    Returns
    -------
    float
        European call price.
    """
    return heston_price_european_call(
        S0=S0, K=K, tau=tau,
        r=params['r'], delta=params['delta'],
        kappa=params['kappa'], theta=params['theta'],
        sigma_nu=params['sigma_nu'], rho=params['rho'],
        v0=params['v0'],
    )

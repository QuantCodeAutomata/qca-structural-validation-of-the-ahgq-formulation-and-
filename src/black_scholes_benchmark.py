import numpy as np
from scipy.stats import norm
from typing import Dict, List

from bs_reduction import get_bs_params, mellin_price_bs_reduced


def black_scholes_call(
    S: float,
    K: float,
    r: float,
    delta: float,
    tau: float,
    sigma: float,
) -> float:
    """Standard Black-Scholes European call formula.

    C = S*exp(-delta*tau)*N(d1) - K*exp(-r*tau)*N(d2)

    Parameters
    ----------
    S     : float  Spot price.
    K     : float  Strike price.
    r     : float  Risk-free rate.
    delta : float  Dividend yield.
    tau   : float  Time to maturity (years).
    sigma : float  Volatility (annualised).

    Returns
    -------
    float  European call price.
    """
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(S / K) + (r - delta + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    return S * np.exp(-delta * tau) * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)


def black_scholes_from_params(
    params: Dict, S0: float, K: float, tau: float
) -> float:
    """Price a European call using Black-Scholes from a parameter dictionary.

    Extracts sigma = sqrt(params['v0']) and delegates to black_scholes_call.

    Parameters
    ----------
    params : dict  Must contain 'v0', 'r', 'delta'.
    S0     : float Spot price.
    K      : float Strike price.
    tau    : float Time to maturity.

    Returns
    -------
    float  European call price.
    """
    sigma = np.sqrt(params['v0'])
    return black_scholes_call(S0, K, params['r'], params['delta'], tau, sigma)


def compare_bs_methods(
    params: Dict,
    S0: float = 100.0,
    K: float = 100.0,
    taus: List[float] = None,
    variances: List[float] = None,
    c: float = -1.5,
    eta_max: float = 200.0,
    N: int = 2000,
) -> List[Dict]:
    """Compare Mellin-reduced BS price vs closed-form BS across scenarios.

    Parameters
    ----------
    params    : dict  Base parameter dict ('r', 'delta' are taken from it).
    S0        : float Spot price (default 100).
    K         : float Strike (default 100).
    taus      : list  Maturities to sweep (default [0.5, 1.0]).
    variances : list  Variance levels sigma^2 (default [0.04]).
    c         : float Contour real part (default -1.5).
    eta_max   : float Contour half-range (default 200).
    N         : int   Trapezoidal nodes (default 2000).

    Returns
    -------
    list of dict, one row per (tau, variance) combination, each with keys:
        tau, variance, mellin_price, bs_price, abs_error.
    """
    if taus is None:
        taus = [0.5, 1.0]
    if variances is None:
        variances = [0.04]

    rows = []
    for tau in taus:
        for v in variances:
            p = get_bs_params(sigma_sq=float(v), r=params['r'], delta=params['delta'])
            mellin_p = mellin_price_bs_reduced(p, S0, K, float(tau),
                                               c=c, eta_max=eta_max, N=N)
            bs_p = black_scholes_from_params(p, S0, K, float(tau))
            rows.append({
                'tau': float(tau),
                'variance': float(v),
                'mellin_price': mellin_p,
                'bs_price': bs_p,
                'abs_error': abs(mellin_p - bs_p),
            })
    return rows

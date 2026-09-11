import numpy as np
from typing import Dict, Tuple


def d_q(q: complex, params: Dict) -> complex:
    """
    Compute d_q = sqrt((kappa + rho*sigma_nu*q)^2 - sigma_nu^2*(q^2 + q))
    This is the discriminant-based quantity in the Heston Riccati closed form.
    Uses principal branch of sqrt (will be unwrapped for contours in branch_tracking.py).
    """
    kappa = params['kappa']
    rho = params['rho']
    sigma_nu = params['sigma_nu']
    beta = kappa + rho * sigma_nu * q
    return np.sqrt(beta ** 2 - sigma_nu ** 2 * (q ** 2 + q))


def E_tau(tau: float, q: complex, params: Dict) -> complex:
    """
    Compute E_tau(q) = cosh(d_q*tau/2) + ((kappa + rho*sigma_nu*q)/d_q)*sinh(d_q*tau/2)
    Handle degenerate case d_q -> 0 using limit sinh(x)/x -> 1.
    """
    kappa = params['kappa']
    rho = params['rho']
    sigma_nu = params['sigma_nu']
    dq = d_q(q, params)
    beta = kappa + rho * sigma_nu * q
    if abs(dq) < 1e-10:
        # limit: (beta/dq)*sinh(dq*tau/2) -> beta*(tau/2)
        return 1.0 + beta * (tau / 2)
    half_tau = tau / 2
    return np.cosh(dq * half_tau) + (beta / dq) * np.sinh(dq * half_tau)


def D_closed_form(tau: float, q: complex, params: Dict, dq: complex = None) -> complex:
    """
    Closed-form transported variance momentum:
    D_cf(tau,q) = ((q^2+q)*sinh(d_q*tau/2)) / (d_q*cosh(d_q*tau/2) + (kappa + rho*sigma_nu*q)*sinh(d_q*tau/2))
                = ((q^2+q)*sinh(d_q*tau/2)) / (d_q * E_tau(q))
    Handle: D(0,q) = 0, degenerate d_q=0 case.
    """
    if tau == 0:
        return 0.0 + 0j
    kappa = params['kappa']
    rho = params['rho']
    sigma_nu = params['sigma_nu']
    if dq is None:
        dq = d_q(q, params)
    beta = kappa + rho * sigma_nu * q
    q2q = q ** 2 + q
    half_tau = tau / 2
    if abs(dq) < 1e-10:
        # E_tau -> 1 + beta*(tau/2);  sinh(dq*ht)/dq -> tau/2
        E = 1.0 + beta * half_tau
        return q2q * half_tau / E
    sinh_ht = np.sinh(dq * half_tau)
    cosh_ht = np.cosh(dq * half_tau)
    E = cosh_ht + (beta / dq) * sinh_ht
    return q2q * sinh_ht / (dq * E)


def A_closed_form(tau: float, q: complex, params: Dict,
                  log_E: complex = None, dq: complex = None) -> complex:
    """
    Closed-form amplitude:
    A_cf(tau,q) = -[(r-delta)*q + r]*tau + (kappa*theta*(kappa + rho*sigma_nu*q)/sigma_nu^2)*tau
                  - (2*kappa*theta/sigma_nu^2)*log(E_tau(q))
    Use pre-computed log_E for branch-consistent evaluation.
    """
    if tau == 0:
        return 0.0 + 0j
    kappa = params['kappa']
    rho = params['rho']
    sigma_nu = params['sigma_nu']
    theta = params['theta']
    r = params['r']
    delta = params['delta']
    beta = kappa + rho * sigma_nu * q
    if log_E is None:
        if dq is None:
            dq = d_q(q, params)
        if abs(dq) < 1e-10:
            E = 1.0 + beta * (tau / 2)
        else:
            half_tau = tau / 2
            E = np.cosh(dq * half_tau) + (beta / dq) * np.sinh(dq * half_tau)
        log_E = np.log(E)
    sigma2 = sigma_nu ** 2
    linear = -((r - delta) * q + r) * tau
    riccati = kappa * theta * beta / sigma2 * tau
    log_term = -2.0 * kappa * theta / sigma2 * log_E
    return linear + riccati + log_term


def verify_riccati_residual(tau: float, q: complex, params: Dict, h: float = 1e-7) -> float:
    """
    Verify dD/dtau = (1/2)*sigma_nu^2*D^2 - (rho*sigma_nu*q + kappa)*D + (1/2)*(q^2+q)
    using complex-step differentiation in tau.
    For complex-valued D, the full analytic derivative is (D(tau+ih) - D(tau)) / (ih),
    which avoids floating-point cancellation while recovering both real and imaginary parts.
    Returns absolute residual.
    """
    kappa = params['kappa']
    rho = params['rho']
    sigma_nu = params['sigma_nu']
    D = D_closed_form(tau, q, params)
    D_cs = D_closed_form(tau + 1j * h, q, params)
    dDdtau = (D_cs - D) / (1j * h)
    rhs = (0.5 * sigma_nu ** 2 * D ** 2
           - (rho * sigma_nu * q + kappa) * D
           + 0.5 * (q ** 2 + q))
    return abs(dDdtau - rhs)


def verify_amplitude_residual(tau: float, q: complex, params: Dict, h: float = 1e-7) -> float:
    """
    Verify dA/dtau = -(r-delta)*q + kappa*theta*D - r
    using complex-step differentiation in tau.
    For complex-valued A, the full analytic derivative is (A(tau+ih) - A(tau)) / (ih).
    Returns absolute residual.
    """
    kappa = params['kappa']
    theta = params['theta']
    r = params['r']
    delta = params['delta']
    A = A_closed_form(tau, q, params)
    A_cs = A_closed_form(tau + 1j * h, q, params)
    dAdtau = (A_cs - A) / (1j * h)
    D = D_closed_form(tau, q, params)
    rhs = -(r - delta) * q + kappa * theta * D - r
    return abs(dAdtau - rhs)


def sigma_nu_zero_reduction(tau: float, q: complex, params: Dict) -> Tuple[complex, complex]:
    """
    Special case sigma_nu = 0: Riccati becomes linear ODE:
    dD/dtau = -kappa*D + (1/2)*(q^2+q),  D(0)=0
    Solution:
        kappa != 0: D(tau,q) = (q^2+q)/(2*kappa) * (1 - exp(-kappa*tau))
        kappa  = 0: D(tau,q) = (q^2+q)/2 * tau   (L'Hopital limit)
    Returns (D, A) for the linear case.
    """
    kappa = params['kappa']
    theta = params['theta']
    r = params['r']
    delta = params['delta']
    q2q = q ** 2 + q

    if abs(kappa) < 1e-14:
        # kappa → 0 continuous limit
        D = q2q / 2.0 * tau
        integral_D = q2q * tau ** 2 / 4.0          # ∫₀^τ D(s)ds = q2q/2 * τ²/2
    else:
        exp_neg = np.exp(-kappa * tau)
        D = q2q / (2.0 * kappa) * (1.0 - exp_neg)
        # ∫₀^τ D(s)ds = (q^2+q)/(2κ) * [τ + (e^{-κτ}-1)/κ]
        integral_D = q2q / (2.0 * kappa) * (tau + (exp_neg - 1.0) / kappa)

    A = kappa * theta * integral_D - ((r - delta) * q + r) * tau
    return D, A

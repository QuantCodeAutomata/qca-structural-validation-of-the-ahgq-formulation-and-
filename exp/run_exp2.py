"""
Experiment 2 — Closed-Form Riccati, Projective Linearisation, and Maturity Checks
===================================================================================
Validates the Mellin-projective representation by:
  1. Implementing projective linearisation via A_R(q) and M_R(tau,q)=exp(tau A_R(q)).
  2. Computing D(tau,q) from both projective transport and closed-form and comparing.
  3. Verifying the Riccati and amplitude ODEs with finite-difference residuals.
  4. Enforcing continuous complex branches along the contour.
  5. Verifying maturity conditions D(0,q)=0 and A(0,q)=0.
  6. Testing edge cases: E_tau near zero, degenerate d_q, sigma_nu=0.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from scipy.linalg import expm
from typing import Dict, List
import json, pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from heston_ahgq import get_default_params
from closed_forms import (
    d_q, E_tau, D_closed_form, A_closed_form,
    verify_riccati_residual, verify_amplitude_residual,
    sigma_nu_zero_reduction,
)
from branch_tracking import (
    build_contour, compute_contour_dq_and_logE, D_and_A_on_contour,
    continuous_sqrt, continuous_log,
)


RESULTS_DIR = pathlib.Path(__file__).parents[1] / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Helper: projective linearisation matrix and transport
# ---------------------------------------------------------------------------

def A_R_matrix(q: complex, params: Dict) -> np.ndarray:
    """
    Projective linearisation matrix for the Riccati equation.
    dD/dtau = alpha*D^2 + beta*D + gamma
    A_R(q) = [[beta/2, gamma], [-alpha, -beta/2]]
    where alpha = sigma_nu^2/2, beta = -(rho*sigma_nu*q + kappa), gamma = (q^2+q)/2.
    """
    sigma_nu = params['sigma_nu']
    kappa    = params['kappa']
    rho      = params['rho']
    alpha = 0.5 * sigma_nu**2
    beta  = -(rho * sigma_nu * q + kappa)
    gamma = 0.5 * (q**2 + q)
    return np.array([[beta / 2.0, gamma], [-alpha, -beta / 2.0]], dtype=complex)


def D_projective(tau: float, q: complex, params: Dict) -> complex:
    """
    Compute D(tau, q) via projective linearisation:
    M_R(tau) = exp(tau * A_R(q)),  D_proj = m_12 / m_22.
    """
    A_R = A_R_matrix(q, params)
    M_R = expm(tau * A_R)
    m12, m22 = M_R[0, 1], M_R[1, 1]
    if abs(m22) < 1e-30:
        return np.nan + 0j
    return m12 / m22


# ---------------------------------------------------------------------------
# Check 1 — Maturity conditions D(0,q)=0, A(0,q)=0
# ---------------------------------------------------------------------------

def check_maturity_conditions(params: Dict) -> Dict:
    """Verify D(0,q)=0 and A(0,q)=0 for several complex q values."""
    q_vals = [0.5, 1.0, 2.0, 0.5 + 1j, -1.5 + 2j]
    max_D_err = 0.0
    max_A_err = 0.0
    for q in q_vals:
        D0 = D_closed_form(0.0, q, params)
        A0 = A_closed_form(0.0, q, params)
        max_D_err = max(max_D_err, abs(D0))
        max_A_err = max(max_A_err, abs(A0))

    result = {
        'claim': 'D(0,q)=0 and A(0,q)=0',
        'max_D_error': max_D_err,
        'max_A_error': max_A_err,
        'pass': (max_D_err < 1e-14) and (max_A_err < 1e-14),
    }
    print(f"  [2-1] Maturity conditions: max|D(0,q)|={max_D_err:.2e}, "
          f"max|A(0,q)|={max_A_err:.2e}  {'PASS' if result['pass'] else 'FAIL'}")
    return result


# ---------------------------------------------------------------------------
# Check 2 — Projective linearisation vs closed form for D
# ---------------------------------------------------------------------------

def check_projective_vs_closedform(params: Dict) -> Dict:
    """Compare D_proj (from M_R) vs D_cf (closed form) for real q values."""
    tau_vals = [0.5, 1.0, 2.0]
    q_vals   = [0.5, 1.0, 1.5, 2.0]
    max_err = 0.0
    for tau in tau_vals:
        for q in q_vals:
            D_proj = D_projective(tau, float(q), params)
            D_cf   = D_closed_form(tau, float(q), params)
            err = abs(D_proj - D_cf)
            max_err = max(max_err, err)

    result = {
        'claim': 'D_proj (projective linearisation) == D_cf (closed form)',
        'tau_vals': tau_vals,
        'q_vals': q_vals,
        'max_error': max_err,
        'pass': max_err < 1e-10,
    }
    print(f"  [2-2] Projective vs closed-form D: max error = {max_err:.2e}  "
          f"{'PASS' if result['pass'] else 'FAIL'}")
    return result


# ---------------------------------------------------------------------------
# Check 3 — Riccati and amplitude ODE residuals
# ---------------------------------------------------------------------------

def check_ode_residuals(params: Dict) -> Dict:
    """Verify the Riccati and amplitude ODEs via finite differencing in tau."""
    tau_vals = [0.25, 0.5, 1.0, 2.0]
    q_vals   = [0.5 + 0j, 1.0 + 0j, -1.5 + 0.5j, -1.5 + 2.0j]
    max_D_res = 0.0
    max_A_res = 0.0
    for tau in tau_vals:
        for q in q_vals:
            res_D = verify_riccati_residual(tau, q, params)
            res_A = verify_amplitude_residual(tau, q, params)
            max_D_res = max(max_D_res, abs(res_D))
            max_A_res = max(max_A_res, abs(res_A))

    result = {
        'claim': 'D and A satisfy their respective ODEs',
        'max_riccati_residual': max_D_res,
        'max_amplitude_residual': max_A_res,
        'pass': (max_D_res < 1e-5) and (max_A_res < 1e-5),
    }
    print(f"  [2-3] ODE residuals: Riccati={max_D_res:.2e}, "
          f"Amplitude={max_A_res:.2e}  {'PASS' if result['pass'] else 'FAIL'}")
    return result


# ---------------------------------------------------------------------------
# Check 4 — Branch continuity on the contour
# ---------------------------------------------------------------------------

def check_branch_continuity(params: Dict) -> Dict:
    """Verify continuous sqrt(d_q) and log(E_tau) along a vertical contour."""
    c = -1.5
    eta_max = 100.0
    N = 500
    tau = 1.0
    contour = build_contour(c, eta_max, N)
    dq_arr, logE_arr, E_arr, min_abs_E, max_jump = compute_contour_dq_and_logE(
        contour, tau, params
    )

    # Check min |E_tau| > tolerance (no Riccati poles)
    # Check max adjacent jump in log(E_tau) < 1 (continuous branches)
    result = {
        'claim': 'Continuous branches of d_q and log(E_tau) along contour',
        'contour_c': c,
        'eta_max': eta_max,
        'N': N,
        'min_abs_E': min_abs_E,
        'max_adjacent_jump_logE': max_jump,
        'pass': (min_abs_E > 0.01) and (max_jump < 0.1),
    }
    print(f"  [2-4] Branch continuity: min|E_tau|={min_abs_E:.4f}, "
          f"max_jump={max_jump:.4e}  {'PASS' if result['pass'] else 'FAIL'}")
    return result, dq_arr, logE_arr, E_arr, contour


# ---------------------------------------------------------------------------
# Check 5 — Sigma_nu = 0 reduction (linear Riccati)
# ---------------------------------------------------------------------------

def check_sigma_nu_zero(params: Dict) -> Dict:
    """Verify the linear Riccati solution for sigma_nu = 0."""
    params_bs = dict(params)
    params_bs['sigma_nu'] = 0.0
    params_bs['rho'] = 0.0

    q_vals = [0.5, 1.0, 2.0]
    tau_vals = [0.5, 1.0, 2.0]
    max_err = 0.0
    for tau in tau_vals:
        for q in q_vals:
            D_lin, _ = sigma_nu_zero_reduction(tau, q, params_bs)
            # ODE solution: D = (q^2+q)/(2*kappa) * (1 - exp(-kappa*tau))
            kappa = params['kappa']
            D_expected = (q**2 + q) / (2 * kappa) * (1 - np.exp(-kappa * tau))
            err = abs(D_lin - D_expected)
            max_err = max(max_err, err)

    result = {
        'claim': 'sigma_nu=0 linear Riccati D=(q^2+q)/(2kappa)*(1-exp(-kappa*tau))',
        'max_error': max_err,
        'pass': max_err < 1e-12,
    }
    print(f"  [2-5] sigma_nu=0 reduction: max error = {max_err:.2e}  "
          f"{'PASS' if result['pass'] else 'FAIL'}")
    return result


# ---------------------------------------------------------------------------
# Check 6 — E_tau near-zero diagnostic
# ---------------------------------------------------------------------------

def check_etau_diagnostics(params: Dict) -> Dict:
    """Scan several (c, tau) pairs and report min |E_tau| for each."""
    c_vals  = [-1.25, -1.5, -2.0]
    tau_vals = [0.5, 1.0, 5.0, 10.0]
    eta_max = 150.0
    N = 300
    records = []
    for c in c_vals:
        for tau in tau_vals:
            contour = build_contour(c, eta_max, N)
            E_arr = np.array([E_tau(tau, q, params) for q in contour], dtype=complex)
            min_E = float(np.min(np.abs(E_arr)))
            records.append({'c': c, 'tau': tau, 'min_abs_E': min_E,
                            'admissible': min_E > 0.05})

    result = {
        'claim': 'E_tau(q) stays away from zero for admissible contours',
        'records': records,
        'pass': all(r['admissible'] for r in records if r['c'] == -1.5 and r['tau'] <= 1.0),
    }
    print(f"  [2-6] E_tau diagnostics (admissible = min|E|>0.05):")
    for r in records:
        flag = 'OK' if r['admissible'] else 'WARNING'
        print(f"         c={r['c']:5.2f}, tau={r['tau']:5.1f}: "
              f"min|E|={r['min_abs_E']:.4f}  {flag}")
    return result


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_exp2() -> Dict:
    print("\n" + "="*70)
    print("EXPERIMENT 2: Closed-Form Riccati and Projective Linearisation")
    print("="*70)
    params = get_default_params()
    print(f"\nParameters: {params}\n")

    results = {}
    results['maturity_conditions']       = check_maturity_conditions(params)
    results['projective_vs_closedform']  = check_projective_vs_closedform(params)
    results['ode_residuals']             = check_ode_residuals(params)
    branch_result, dq_arr, logE_arr, E_arr, contour = check_branch_continuity(params)
    results['branch_continuity']         = branch_result
    results['sigma_nu_zero']             = check_sigma_nu_zero(params)
    results['etau_diagnostics']          = check_etau_diagnostics(params)

    n_pass = sum(1 for v in results.values() if isinstance(v, dict) and v.get('pass', False))
    n_total = len(results)
    print(f"\n  Summary: {n_pass}/{n_total} checks passed.")

    # ---- Figures ---------------------------------------------------------
    eta_vals = np.imag(contour)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Experiment 2 — Branch Continuity Diagnostics')

    ax = axes[0, 0]
    ax.plot(eta_vals, np.abs(E_arr), 'b-', lw=1)
    ax.set_xlabel('η (imaginary part of q)')
    ax.set_ylabel('|E_τ(q)|')
    ax.set_title('Modulus of E_τ (c = -1.5, τ = 1)')
    ax.axhline(0.05, color='r', linestyle='--', label='threshold 0.05')
    ax.legend()

    ax = axes[0, 1]
    ax.plot(eta_vals, np.imag(logE_arr), 'g-', lw=1)
    ax.set_xlabel('η')
    ax.set_ylabel('Im[log E_τ(q)]')
    ax.set_title('Continuous Im[log E_τ]')

    ax = axes[1, 0]
    ax.plot(eta_vals, np.real(dq_arr), 'r-', lw=1, label='Re')
    ax.plot(eta_vals, np.imag(dq_arr), 'b-', lw=1, label='Im')
    ax.set_xlabel('η')
    ax.set_ylabel('d_q')
    ax.set_title('Continuous d_q(q) on contour')
    ax.legend()

    # D and A real parts along contour
    D_arr, A_arr, *_ = D_and_A_on_contour(contour, 1.0, params)
    ax = axes[1, 1]
    ax.plot(eta_vals, np.real(D_arr), 'r-', lw=1, label='Re[D]')
    ax.plot(eta_vals, np.real(A_arr), 'b-', lw=1, label='Re[A]')
    ax.set_xlabel('η')
    ax.set_ylabel('Value')
    ax.set_title('Re[D(τ,q)] and Re[A(τ,q)] along contour')
    ax.legend()

    plt.tight_layout()
    fig_path = RESULTS_DIR / 'exp2_branch_diagnostics.png'
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Figure saved to {fig_path}")

    return results


if __name__ == '__main__':
    import json

    def _serial(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, complex):
            return {'re': obj.real, 'im': obj.imag}
        return str(obj)

    results = run_exp2()
    report_path = RESULTS_DIR / 'exp2_report.json'
    with open(report_path, 'w') as f:
        json.dump(results, f, indent=2, default=_serial)
    print(f"Report saved to {report_path}")

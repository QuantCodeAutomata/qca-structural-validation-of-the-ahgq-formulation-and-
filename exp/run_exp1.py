"""
Experiment 1 — Structural Validation of the AHGQ Formulation for the Heston Model
===================================================================================
Validates the geometric-structural claims of the AHGQ formulation by:
  1. Reconstructing the Heston affine pricing symbol and verifying C_A = C_s + C_H.
  2. Computing the symplectic transport M_s(t) and verifying M_s^T J_4 M_s = J_4.
  3. Deriving the characteristic field and applying momentum/coordinate polarisation.
  4. Verifying the Heston Riccati equation is reproduced under momentum polarisation.
  5. Verifying the Heston pricing generator is reproduced under coordinate polarisation.
All checks are performed both numerically (numpy) and symbolically (sympy).
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from scipy.linalg import expm
from typing import Dict, List
import json, pathlib

from heston_ahgq import (
    get_default_params, build_symbol, split_symbol,
    Ks_matrix, Ms_matrix, J4_matrix, verify_symplectic,
    R_function, F_function, riccati_rhs, amplitude_rhs,
    momentum_polarization_operator, coordinate_polarization_generator,
    symbolic_verification,
)


RESULTS_DIR = pathlib.Path(__file__).parents[1] / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Check 1 — Symbol decomposition C_A = C_s + C_H
# ---------------------------------------------------------------------------

def check_symbol_decomposition(params: Dict) -> Dict:
    """Verify C_A = C_s + C_H numerically for random (x, v, p_x, p_v) values."""
    rng = np.random.default_rng(42)
    n_checks = 20
    max_residual = 0.0
    for _ in range(n_checks):
        x, v, p_x, p_v = rng.uniform(-2, 2, 4)
        v = abs(v)          # variance must be positive
        C_A = build_symbol(params, x, v, p_x, p_v)
        _, C_s, C_H = split_symbol(params, x, v, p_x, p_v)
        residual = abs(C_A - C_s - C_H)
        max_residual = max(max_residual, residual)

    result = {
        'claim': 'C_A = C_s + C_H',
        'n_checks': n_checks,
        'max_residual': max_residual,
        'pass': max_residual < 1e-12,
    }
    print(f"  [1a] Symbol decomposition: max residual = {max_residual:.2e}  "
          f"{'PASS' if result['pass'] else 'FAIL'}")
    return result


# ---------------------------------------------------------------------------
# Check 2 — Symplectic identity M_s(t)^T J_4 M_s(t) = J_4
# ---------------------------------------------------------------------------

def check_symplectic_identity(params: Dict) -> Dict:
    """Verify symplectic identity at t in {0, 0.1, 1.0, 2.0}."""
    t_values = [0.0, 0.1, 1.0, 2.0]
    errors = {}
    for t in t_values:
        err = verify_symplectic(t, params)
        errors[t] = err

    max_err = max(errors.values())
    result = {
        'claim': 'M_s(t)^T J_4 M_s(t) = J_4',
        't_values': t_values,
        'errors': {str(t): v for t, v in errors.items()},
        'max_error': max_err,
        'pass': max_err < 1e-12,
    }
    print(f"  [2]  Symplectic identity: max error = {max_err:.2e}  "
          f"{'PASS' if result['pass'] else 'FAIL'}")
    for t, err in errors.items():
        print(f"         t = {t}: error = {err:.2e}")
    return result


# ---------------------------------------------------------------------------
# Check 3 — Closed-form M_s vs scipy.linalg.expm
# ---------------------------------------------------------------------------

def check_ms_closed_form(params: Dict) -> Dict:
    """Compare closed-form M_s(t) to scipy.linalg.expm for several t values."""
    kappa = params['kappa']
    K_s = Ks_matrix(params)
    t_values = [0.1, 0.5, 1.0, 2.0]
    max_err = 0.0
    for t in t_values:
        M_expm = expm(t * K_s)
        # Closed form
        a_t = (np.exp(kappa * t) - 1.0) / (2.0 * kappa)
        b_t = (1.0 - np.exp(-kappa * t)) / (2.0 * kappa)
        M_cf = np.array([
            [1, a_t, 0, 0],
            [0, np.exp(kappa * t), 0, 0],
            [0, 0, 1, 0],
            [0, 0, -b_t, np.exp(-kappa * t)],
        ])
        err = np.max(np.abs(M_expm - M_cf))
        max_err = max(max_err, err)

    result = {
        'claim': 'M_s(t) closed form matches expm(t K_s)',
        't_values': t_values,
        'max_error': max_err,
        'pass': max_err < 1e-10,
    }
    print(f"  [3]  M_s closed form vs expm: max error = {max_err:.2e}  "
          f"{'PASS' if result['pass'] else 'FAIL'}")
    return result


# ---------------------------------------------------------------------------
# Check 4 — Characteristic field momentum polarisation
# ---------------------------------------------------------------------------

def check_momentum_polarization(params: Dict) -> Dict:
    """
    Verify the reduced characteristic operator is X_Theta^{mom} = partial_t + R partial_{p_v} - F.
    Uses analytical cross-check: riccati_rhs(D, q, params) = R(-q, D) and F(-q, D) = amplitude_rhs.
    """
    op = momentum_polarization_operator(params)

    # Spot check R(-q, D) == riccati_rhs(D, q, params) for several (q, D) pairs
    rng = np.random.default_rng(7)
    n = 10
    max_R_residual = 0.0
    max_F_residual = 0.0
    for _ in range(n):
        q = rng.uniform(0.5, 3.0)
        D = rng.uniform(0.0, 2.0)
        R_val = op['R'](-q, D)          # R(p_x, p_v) with p_x=-q, p_v=D
        ric = riccati_rhs(D, q, params)
        max_R_residual = max(max_R_residual, abs(R_val - ric))

        F_val = op['F'](-q, D)          # F(p_x, p_v) = (r-delta)*p_x + kappa*theta*p_v - r
        amp = amplitude_rhs(D, q, params)
        max_F_residual = max(max_F_residual, abs(F_val - amp))

    result = {
        'claim': 'X_Theta^{mom} = partial_t + R partial_{p_v} - F',
        'R_residual': max_R_residual,
        'F_residual': max_F_residual,
        'pass': (max_R_residual < 1e-12) and (max_F_residual < 1e-12),
    }
    print(f"  [4]  Momentum polarisation: R residual = {max_R_residual:.2e}, "
          f"F residual = {max_F_residual:.2e}  "
          f"{'PASS' if result['pass'] else 'FAIL'}")
    return result


# ---------------------------------------------------------------------------
# Check 5 — Riccati equation from momentum dynamics
# ---------------------------------------------------------------------------

def check_riccati_equation(params: Dict) -> Dict:
    """
    Verify that D(tau, q) = p_v(tau, q) satisfies the Heston Riccati equation
    by numerically integrating it via scipy and comparing to the closed-form.
    """
    from scipy.integrate import solve_ivp
    from closed_forms import D_closed_form

    q_values = [0.5, 1.0, 2.0]
    tau_end = 1.0
    max_err = 0.0
    for q in q_values:
        def rhs(tau, D):
            return [riccati_rhs(D[0], q, params)]

        sol = solve_ivp(rhs, [0, tau_end], [0.0], max_step=0.01, rtol=1e-10, atol=1e-12)
        D_ode = sol.y[0, -1]
        D_cf = D_closed_form(tau_end, float(q), params).real
        err = abs(D_ode - D_cf)
        max_err = max(max_err, err)

    result = {
        'claim': 'ODE-integrated D(tau,q) equals closed-form D_cf',
        'q_values': q_values,
        'max_error': max_err,
        'pass': max_err < 1e-8,
    }
    print(f"  [5]  Riccati ODE vs closed form: max error = {max_err:.2e}  "
          f"{'PASS' if result['pass'] else 'FAIL'}")
    return result


# ---------------------------------------------------------------------------
# Check 6 — Coordinate polarisation: Heston pricing generator
# ---------------------------------------------------------------------------

def check_coordinate_polarization(params: Dict) -> Dict:
    """Verify the coordinate-polarised operator matches the Heston generator."""
    gen = coordinate_polarization_generator(params)
    v_test = 0.04
    tol = 1e-12
    checks = {
        'drift_x':    abs(gen['drift_x'](v_test) - ((params['r'] - params['delta']) - v_test / 2)),
        'drift_v':    abs(gen['drift_v'](v_test) - params['kappa'] * (params['theta'] - v_test)),
        'diff_xx':    abs(gen['diff_xx'](v_test) - 0.5 * v_test),
        'diff_xv':    abs(gen['diff_xv'](v_test) - params['rho'] * params['sigma_nu'] * v_test),
        'diff_vv':    abs(gen['diff_vv'](v_test) - 0.5 * params['sigma_nu']**2 * v_test),
        'discount':   abs(gen['discount'] - (-params['r'])),
    }
    max_err = max(checks.values())
    result = {
        'claim': 'Coord-polarised operator = Heston pricing generator',
        'residuals': {k: float(v) for k, v in checks.items()},
        'max_error': max_err,
        'pass': max_err < tol,
    }
    print(f"  [6]  Coordinate polarisation: max error = {max_err:.2e}  "
          f"{'PASS' if result['pass'] else 'FAIL'}")
    return result


# ---------------------------------------------------------------------------
# Check 7 — Symbolic verification via SymPy
# ---------------------------------------------------------------------------

def check_symbolic(params: Dict) -> Dict:
    """Run symbolic checks using SymPy."""
    sym_res = symbolic_verification(params)
    overall_pass = all(v.get('pass', False) if isinstance(v, dict) else v
                       for v in sym_res.values())
    sym_res['pass'] = overall_pass
    print(f"  [7]  Symbolic verification: {'PASS' if overall_pass else 'FAIL'}")
    for key, val in sym_res.items():
        if isinstance(val, dict):
            print(f"         {key}: {'PASS' if val.get('pass') else 'FAIL'}  "
                  f"(residual={val.get('residual', val.get('max_error', 'N/A'))})")
    return sym_res


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_exp1() -> Dict:
    """Run all Experiment 1 structural checks and return results."""
    print("\n" + "="*70)
    print("EXPERIMENT 1: Structural Validation of the AHGQ Formulation")
    print("="*70)
    params = get_default_params()
    print(f"\nParameters: {params}\n")

    results = {}
    results['symbol_decomposition'] = check_symbol_decomposition(params)
    results['symplectic_identity']  = check_symplectic_identity(params)
    results['ms_closed_form']       = check_ms_closed_form(params)
    results['momentum_polarization'] = check_momentum_polarization(params)
    results['riccati_equation']     = check_riccati_equation(params)
    results['coordinate_polarization'] = check_coordinate_polarization(params)
    results['symbolic_verification'] = check_symbolic(params)

    n_pass = sum(1 for k, v in results.items()
                 if isinstance(v, dict) and v.get('pass', False))
    n_total = len(results)
    print(f"\n  Summary: {n_pass}/{n_total} checks passed.")
    return results


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    results = run_exp1()

    # ---- save JSON report ------------------------------------------------
    report_path = RESULTS_DIR / 'exp1_report.json'
    # Convert non-serialisable types
    def _serial(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)

    with open(report_path, 'w') as f:
        json.dump(results, f, indent=2, default=_serial)
    print(f"\nReport saved to {report_path}")

    # ---- simple pass/fail summary figure ---------------------------------
    fig, ax = plt.subplots(figsize=(9, 4))
    labels, errors = [], []
    label_map = {
        'symbol_decomposition': 'C_A=C_s+C_H',
        'symplectic_identity': 'M_s^T J4 M_s=J4',
        'ms_closed_form': 'M_s closed form',
        'momentum_polarization': 'Mom. polarisation',
        'riccati_equation': 'Riccati ODE',
        'coordinate_polarization': 'Coord. polarisation',
    }
    for key, lbl in label_map.items():
        v = results.get(key, {})
        err = v.get('max_error', v.get('max_residual', v.get('R_residual', 0)))
        if err is None:
            err = 0.0
        labels.append(lbl)
        errors.append(float(err) if err else 1e-16)

    colors = ['#2ca02c' if e < 1e-8 else '#d62728' for e in errors]
    bars = ax.bar(labels, [np.log10(max(e, 1e-20)) for e in errors], color=colors, edgecolor='k')
    ax.axhline(-12, color='navy', linestyle='--', label='Threshold 1e-12')
    ax.set_ylabel('log₁₀(Max Residual)')
    ax.set_title('Experiment 1 — AHGQ Structural Checks')
    ax.set_ylim(-20, 2)
    ax.legend()
    plt.xticks(rotation=20, ha='right')
    plt.tight_layout()
    fig_path = RESULTS_DIR / 'exp1_checks.png'
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Figure saved to {fig_path}")

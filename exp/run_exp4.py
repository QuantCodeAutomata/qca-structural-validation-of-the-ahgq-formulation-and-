"""
Experiment 4 — Black-Scholes Reduction from the Reduced Affine Decomposition
=============================================================================
Tests the paper's claim that the BS reduction is obtained only after
*recomputing* the reduced affine decomposition in the sigma_nu=0 limit,
not by restricting the Heston-sector decomposition.

Checks:
  1. Reduced coordinate operator equals the BS log-price generator.
  2. Reduced Riccati becomes linear (gamma_q / kappa analytically).
  3. Recomputed reduced pricing matches the Black-Scholes formula.
  4. Naive sigma_nu=0 restriction of Heston sectors differs structurally.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import json, pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sympy as sp
from heston_ahgq import get_default_params
from bs_reduction import (
    reduced_symbol_sigma_nu_zero,
    coordinate_generator_sigma_nu_zero,
    D_linear_solution,
    A_bs_reduced,
    mellin_price_bs_reduced,
    naive_restriction_check,
    get_bs_params,
)
from black_scholes_benchmark import black_scholes_call


RESULTS_DIR = pathlib.Path(__file__).parents[1] / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Check 1 — Reduced coordinate operator equals the BS generator
# ---------------------------------------------------------------------------

def check_bs_generator(params_bs: dict) -> dict:
    """Verify reduced coord-polarised operator = BS log-price generator."""
    v = params_bs['v0']   # constant variance (= theta in BS limit)
    r, delta = params_bs['r'], params_bs['delta']
    params_bs_v = dict(params_bs)
    params_bs_v['v'] = v

    gen = coordinate_generator_sigma_nu_zero(params_bs_v)
    v_sym = sp.Symbol('v', positive=True)

    # Evaluate symbolic expressions at the specific v value
    coeff_dx_val  = float(gen['coeff_dx'].subs(v_sym, v))
    coeff_dxx_val = float(gen['coeff_dxx'].subs(v_sym, v))
    coeff_dv_val  = float(gen['coeff_dv_bs'])   # should be 0
    discount_val  = float(gen['discount'])

    expected = {
        'drift_x':  (r - delta) - 0.5 * v,
        'diff_xx':  0.5 * v,
        'discount': -r,
        'drift_v':  0.0,
    }
    actual = {
        'drift_x':  coeff_dx_val,
        'diff_xx':  coeff_dxx_val,
        'discount': discount_val,
        'drift_v':  coeff_dv_val,
    }
    residuals = {k: abs(actual[k] - expected[k]) for k in expected}
    max_err = max(residuals.values())

    result = {
        'claim': 'Coord-polarised operator = BS log-price generator',
        'residuals': {k: float(v2) for k, v2 in residuals.items()},
        'max_error': max_err,
        'pass': max_err < 1e-12,
        'no_partial_v_confirmed': bool(gen['no_partial_v']),
    }
    print(f"  [4-1] BS generator: max error = {max_err:.2e}  "
          f"{'PASS' if result['pass'] else 'FAIL'}")
    for k, r_val in residuals.items():
        print(f"         {k}: residual = {r_val:.2e}")
    print(f"         no_partial_v: {gen['no_partial_v']}")
    return result


# ---------------------------------------------------------------------------
# Check 2 — Reduced Riccati becomes linear
# ---------------------------------------------------------------------------

def check_linear_riccati(params_bs: dict) -> dict:
    """Verify D(tau,q) is the analytic solution of the linearised Riccati."""
    kappa = params_bs['kappa']
    q_vals = [0.5, 1.0, 2.0]
    tau_vals = [0.5, 1.0, 2.0]
    max_err = 0.0
    for tau in tau_vals:
        for q in q_vals:
            D_lin = D_linear_solution(tau, q, params_bs)
            D_expected = (q**2 + q) / (2.0 * kappa) * (1.0 - np.exp(-kappa * tau))
            err = abs(D_lin - D_expected)
            max_err = max(max_err, err)

    result = {
        'claim': 'Linear Riccati D = (q^2+q)/(2kappa)*(1-exp(-kappa*tau))',
        'max_error': max_err,
        'pass': max_err < 1e-12,
    }
    print(f"  [4-2] Linear Riccati: max error = {max_err:.2e}  "
          f"{'PASS' if result['pass'] else 'FAIL'}")
    return result


# ---------------------------------------------------------------------------
# Check 3 — Recomputed BS pricing matches Black-Scholes formula
# ---------------------------------------------------------------------------

def check_bs_pricing(params_bs: dict, S0: float = 100.0, K: float = 100.0) -> dict:
    """Compare recomputed reduced pricing against standard BS formula."""
    T_vals    = [0.5, 1.0, 2.0]
    v_levels  = [0.01, 0.04, 0.09]
    max_err   = 0.0
    rows = []

    for T in T_vals:
        for v_const in v_levels:
            p = dict(params_bs)
            p['v0'] = v_const
            p['theta'] = v_const       # frozen variance consistency

            bs_ref   = black_scholes_call(S0, K, p['r'], p['delta'], T, np.sqrt(v_const))
            # Recomputed reduced representation via Mellin inversion (sigma_nu=0)
            mp_price = mellin_price_bs_reduced(p, S0=S0, K=K, tau=T)
            err = abs(bs_ref - mp_price)
            max_err = max(max_err, err)
            rows.append({'T': T, 'v_const': v_const,
                         'bs_ref': bs_ref, 'mp_price': mp_price, 'err': err})
            print(f"         T={T}, v={v_const}: BS={bs_ref:.6f}, "
                  f"Mellin={mp_price:.6f}, err={err:.2e}")

    result = {
        'claim': 'Recomputed reduced pricing matches BS formula',
        'max_error': max_err,
        'pass': max_err < 1e-4,
        'scenarios': rows,
    }
    print(f"  [4-3] BS pricing: max error = {max_err:.2e}  "
          f"{'PASS' if result['pass'] else 'FAIL'}")
    return result


# ---------------------------------------------------------------------------
# Check 4 — Naive sector restriction is structurally different
# ---------------------------------------------------------------------------

def check_naive_restriction(params: dict) -> dict:
    """Show that naive sigma_nu=0 Heston sector restriction differs from correct reduction."""
    x_sym, v_sym, px_sym, pv_sym = sp.symbols('x v p_x p_v', real=True)
    diag = naive_restriction_check(params, x_sym, v_sym, px_sym, pv_sym)
    # structural_mismatch: naive C_s contains (1/2)*v*p_x^2 which the recomputed does not
    mismatch_expr = sp.expand(diag['mismatch_Cs_naive_minus_Cs_red'])
    mismatch_nonzero = mismatch_expr != 0
    totals_agree    = diag.get('totals_agree', False)
    result = {
        'claim': ('Naive sigma_nu=0 restriction of Heston sectors != '
                  'recomputed reduced decomposition'),
        'mismatch_Cs': str(mismatch_expr),
        'totals_agree': totals_agree,
        'structural_mismatch_confirmed': bool(mismatch_nonzero),
        'naive_Cs_has_px_squared': diag.get('naive_Cs_has_px_squared', True),
        'recomputed_Cs_linear_only': diag.get('recomputed_Cs_linear_only', True),
        'notes': diag.get('notes', ''),
        'pass': bool(mismatch_nonzero) and totals_agree,
    }
    print(f"  [4-4] Naive restriction: C_s mismatch = {mismatch_expr}")
    print(f"         totals agree = {totals_agree}, mismatch nonzero = {mismatch_nonzero}")
    print(f"         {'PASS (mismatch confirmed, totals agree)' if result['pass'] else 'FAIL'}")
    return result


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_exp4() -> dict:
    print("\n" + "="*70)
    print("EXPERIMENT 4: Black-Scholes Reduction from Reduced Affine Decomp.")
    print("="*70)

    params_full = get_default_params()
    params_bs   = dict(params_full)
    params_bs['sigma_nu'] = 0.0
    params_bs['rho']      = 0.0         # rho is irrelevant when sigma_nu=0
    params_bs['theta']    = params_bs['v0']   # freeze variance: theta = v0 for BS limit
    params_bs['v']        = params_bs['v0']   # needed by coordinate_generator_sigma_nu_zero
    print(f"\nBS parameters: {params_bs}\n")

    results = {}
    results['bs_generator']     = check_bs_generator(params_bs)
    results['linear_riccati']   = check_linear_riccati(params_bs)
    print("  [4-3] BS pricing comparison:")
    results['bs_pricing']       = check_bs_pricing(params_bs)
    results['naive_restriction'] = check_naive_restriction(params_full)

    n_pass = sum(1 for v in results.values() if isinstance(v, dict) and v.get('pass', False))
    n_total = len(results)
    print(f"\n  Summary: {n_pass}/{n_total} checks passed.")

    # ---- Figure: BS pricing comparison -----------------------------------
    rows = results['bs_pricing']['scenarios']
    T_vals = sorted(set(r['T'] for r in rows))
    v_vals = sorted(set(r['v_const'] for r in rows))

    fig, axes = plt.subplots(1, len(T_vals), figsize=(14, 4), sharey=False)
    for ax, T in zip(axes, T_vals):
        sub = [r for r in rows if r['T'] == T]
        vs   = [r['v_const'] for r in sub]
        bs_p = [r['bs_ref']   for r in sub]
        mp_p = [r['mp_price'] for r in sub]
        ax.bar(np.arange(len(vs)) - 0.2, bs_p, 0.35, label='BS formula', color='steelblue')
        ax.bar(np.arange(len(vs)) + 0.2, mp_p, 0.35, label='Mellin (σ_ν=0)', color='coral')
        ax.set_xticks(range(len(vs)))
        ax.set_xticklabels([f'v={v}' for v in vs])
        ax.set_title(f'T = {T}')
        ax.set_ylabel('Call Price')
        ax.legend(fontsize=7)
    plt.suptitle('Experiment 4 — BS Reduction: Recomputed vs BS Formula')
    plt.tight_layout()
    fig_path = RESULTS_DIR / 'exp4_bs_reduction.png'
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"\nFigure saved to {fig_path}")

    return results


if __name__ == '__main__':
    def _serial(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, complex):
            return {'re': obj.real, 'im': obj.imag}
        return str(obj)

    results = run_exp4()
    report_path = RESULTS_DIR / 'exp4_report.json'
    with open(report_path, 'w') as f:
        json.dump(results, f, indent=2, default=_serial)
    print(f"Report saved to {report_path}")

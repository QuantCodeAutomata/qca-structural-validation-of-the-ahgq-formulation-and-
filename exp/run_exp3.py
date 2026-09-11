"""
Experiment 3 — Mellin-Projective European Call Pricing vs Heston Benchmark
===========================================================================
Reproduces the paper's primary numerical result:
  1. Baseline pricing at ATM (S0=K=100) under standard Heston parameters.
  2. One-at-a-time parameter sweeps: v0, theta, kappa, sigma_nu, rho, T.
  3. Scenario-level error measurement and Feller diagnostics.
  4. Summary table and overlay figure.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pandas as pd
import json, pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from heston_ahgq import get_default_params
from mellin_pricing import price_mellin_call, run_baseline_scenario, parameter_sweep
from benchmark_heston import heston_price_from_params


RESULTS_DIR = pathlib.Path(__file__).parents[1] / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

# ---- Contour settings (documented; see methodology for rationale) ---------
# c = -1.5 (verified admissible for all baseline scenarios)
# eta_max = 300, N = 4000 (convergence-tested; error < 2e-6 for most sweeps)
CONTOUR_C      = -1.5
CONTOUR_ETAMAX = 300.0
CONTOUR_N      = 4000

# ---- Sweep grids (9 nodes per interval, evenly spaced) --------------------
SWEEPS = {
    'v0':       np.linspace(0.01, 0.09, 9),
    'theta':    np.linspace(0.01, 0.09, 9),
    'kappa':    np.linspace(0.50, 5.00, 9),
    'sigma_nu': np.linspace(0.10, 1.00, 9),
    'rho':      np.linspace(-0.90, 0.30, 9),
    'T':        np.linspace(0.50, 10.00, 9),
}


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------

def run_baseline(params: dict) -> dict:
    """Price ATM call under baseline parameters and report results."""
    print("\n--- Baseline scenario ---")
    result = run_baseline_scenario(params, S0=100.0, K=100.0, tau=1.0,
                                   c=CONTOUR_C, eta_max=CONTOUR_ETAMAX, N=CONTOUR_N)
    print(f"  Benchmark  price : {result['benchmark_price']:.8f}")
    print(f"  Mellin     price : {result['mellin_price']:.8f}")
    print(f"  |Error|          : {result['abs_error']:.2e}")
    print(f"  Feller diag      : {result['feller_diag']:.4f}")
    return result


# ---------------------------------------------------------------------------
# Parameter sweeps
# ---------------------------------------------------------------------------

def _rows_to_dict(rows: list) -> dict:
    """Convert list-of-dicts from parameter_sweep into columnar dict."""
    return {
        'param_values':      [r['param_value']     for r in rows],
        'benchmark_prices':  [r['benchmark_price'] for r in rows],
        'mellin_prices':     [r['mellin_price']     for r in rows],
        'abs_errors':        [r['abs_error']        for r in rows],
        'feller_diags':      [r['feller_diag']      for r in rows],
    }


def run_sweeps(params: dict) -> dict:
    """Run all one-at-a-time sweeps and return collected results."""
    all_sweep_results = {}
    for param_name, sweep_vals in SWEEPS.items():
        print(f"\n--- Sweep: {param_name} ---")
        rows = parameter_sweep(
            params,
            sweep_param=param_name,
            sweep_values=sweep_vals,
            S0=100.0, K=100.0, tau_base=1.0,
            c=CONTOUR_C, eta_max=CONTOUR_ETAMAX, N=CONTOUR_N,
        )
        sweep = _rows_to_dict(rows)
        all_sweep_results[param_name] = sweep

        bench_arr  = np.array(sweep['benchmark_prices'])
        mellin_arr = np.array(sweep['mellin_prices'])
        err_arr    = np.array(sweep['abs_errors'])
        feller_arr = np.array(sweep['feller_diags'])

        print(f"  Benchmark  range : [{bench_arr.min():.4f}, {bench_arr.max():.4f}]")
        print(f"  Mellin     range : [{mellin_arr.min():.4f}, {mellin_arr.max():.4f}]")
        print(f"  Max |error|      : {err_arr.max():.2e}")
        print(f"  Feller diag range: [{feller_arr.min():.4f}, {feller_arr.max():.4f}]")

    return all_sweep_results


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def build_summary_table(sweeps: dict) -> pd.DataFrame:
    """Produce a summary DataFrame of sweep-level statistics."""
    rows = []
    for pname, sw in sweeps.items():
        bench  = np.array(sw['benchmark_prices'])
        mellin = np.array(sw['mellin_prices'])
        errs   = np.array(sw['abs_errors'])
        feller = np.array(sw['feller_diags'])
        rows.append({
            'Param':           pname,
            'Bench min':       bench.min(),
            'Bench max':       bench.max(),
            'Mellin min':      mellin.min(),
            'Mellin max':      mellin.max(),
            'Max |error|':     errs.max(),
            'Feller min':      feller.min(),
            'Feller max':      feller.max(),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_sweeps(sweeps: dict, baseline_bench: float, baseline_mellin: float) -> None:
    """Generate overlay plot for all sweeps (benchmark line + Mellin markers)."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    param_labels = {
        'v0':       'Initial Variance v₀',
        'theta':    'Long-run Variance θ',
        'kappa':    'Mean-reversion Speed κ',
        'sigma_nu': 'Vol-of-Vol σᵥ',
        'rho':      'Correlation ρ',
        'T':        'Maturity T (years)',
    }

    for ax, (pname, sw) in zip(axes, sweeps.items()):
        xvals      = sw['param_values']
        bench_arr  = sw['benchmark_prices']
        mellin_arr = sw['mellin_prices']
        err_arr    = np.array(sw['abs_errors'])

        ax.plot(xvals, bench_arr, 'b-o', markersize=4, label='Heston benchmark', lw=1.5)
        ax.plot(xvals, mellin_arr, 'rx', markersize=7, mew=2, label='Mellin-projective')
        ax.set_xlabel(param_labels[pname])
        ax.set_ylabel('Call Price')
        ax.set_title(f'Sweep: {pname}  (max|err|={err_arr.max():.1e})')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Experiment 3 — Mellin-Projective vs Heston Benchmark', fontsize=13)
    plt.tight_layout()
    fig_path = RESULTS_DIR / 'exp3_sweeps.png'
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"\nOverlay figure saved to {fig_path}")


def plot_abs_errors(sweeps: dict) -> None:
    """Plot max absolute error per sweep on log scale."""
    pnames = list(sweeps.keys())
    max_errs = [np.array(sweeps[p]['abs_errors']).max() for p in pnames]

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ['#1f77b4'] * len(pnames)
    ax.bar(pnames, [np.log10(max(e, 1e-20)) for e in max_errs], color=colors, edgecolor='k')
    ax.axhline(-8, color='r', linestyle='--', label='1e-8 target')
    ax.axhline(-6, color='g', linestyle='--', label='1e-6 target')
    ax.set_ylabel('log₁₀(Max |Mellin − Benchmark|)')
    ax.set_title('Experiment 3 — Max Absolute Pricing Error per Sweep')
    ax.legend()
    plt.tight_layout()
    fig_path = RESULTS_DIR / 'exp3_errors.png'
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Error figure saved to {fig_path}")


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_exp3() -> dict:
    print("\n" + "="*70)
    print("EXPERIMENT 3: Mellin-Projective Pricing vs Heston Benchmark")
    print("="*70)
    params = get_default_params()
    print(f"\nParameters: {params}")
    print(f"Contour: c={CONTOUR_C}, eta_max={CONTOUR_ETAMAX}, N={CONTOUR_N}\n")

    baseline = run_baseline(params)
    sweeps   = run_sweeps(params)
    table    = build_summary_table(sweeps)

    print("\n--- Summary Table ---")
    print(table.to_string(index=False))

    plot_sweeps(sweeps, baseline['benchmark_price'], baseline['mellin_price'])
    plot_abs_errors(sweeps)

    return {'baseline': baseline, 'sweeps': sweeps, 'table': table.to_dict()}


if __name__ == '__main__':
    def _serial(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, complex):
            return {'re': obj.real, 'im': obj.imag}
        return str(obj)

    results = run_exp3()
    report_path = RESULTS_DIR / 'exp3_report.json'
    with open(report_path, 'w') as f:
        # table is a nested dict; keep rest
        json.dump(
            {k: v for k, v in results.items() if k != 'table'},
            f, indent=2, default=_serial
        )
    # Save table as CSV
    pd.DataFrame(results['table']).to_csv(RESULTS_DIR / 'exp3_summary_table.csv', index=False)
    print(f"\nReport saved to {report_path}")
    print(f"Summary CSV saved to {RESULTS_DIR / 'exp3_summary_table.csv'}")

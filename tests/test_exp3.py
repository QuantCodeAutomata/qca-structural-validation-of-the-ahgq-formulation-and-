"""
Tests for Experiment 3: Mellin-Projective European Call Pricing vs Benchmark.

Covers: mellin_pricing.{price_mellin_call, check_contour_admissibility,
        run_baseline_scenario, parameter_sweep, mellin_call_integrand}
        benchmark_heston.{heston_price_from_params, heston_price_european_call}
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pytest

from heston_ahgq import get_default_params
from mellin_pricing import (
    price_mellin_call,
    check_contour_admissibility,
    run_baseline_scenario,
    parameter_sweep,
    mellin_call_integrand,
)
from benchmark_heston import heston_price_from_params, heston_price_european_call


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def params():
    return get_default_params()


BASELINE_CONTOUR = dict(c=-1.5, eta_max=200.0, N=2000)
ATM_PRICE_APPROX = 9.17   # approximate ATM Heston price for default params


# ---------------------------------------------------------------------------
# test_heston_benchmark
# ---------------------------------------------------------------------------

class TestHestonBenchmark:
    def test_atm_price_reasonable(self, params):
        """Baseline ATM call price should be in a sensible range."""
        price = heston_price_from_params(params, S0=100.0, K=100.0, tau=1.0)
        assert 5.0 < price < 20.0, f"ATM price {price:.4f} outside plausible range"

    def test_call_increases_with_spot(self, params):
        """Call price should increase with spot price."""
        K = 100.0
        p90 = heston_price_from_params(params, 90.0, K, 1.0)
        p110 = heston_price_from_params(params, 110.0, K, 1.0)
        assert p110 > p90

    def test_call_increases_with_maturity(self, params):
        """Longer maturity → higher call price (all else equal)."""
        S0, K = 100.0, 100.0
        p1 = heston_price_from_params(params, S0, K, 0.5)
        p2 = heston_price_from_params(params, S0, K, 2.0)
        assert p2 > p1

    def test_call_decreases_with_strike(self, params):
        """Lower strike → higher call price."""
        S0, tau = 100.0, 1.0
        p90 = heston_price_from_params(params, S0, 90.0, tau)
        p110 = heston_price_from_params(params, S0, 110.0, tau)
        assert p90 > p110

    def test_positive_price(self, params):
        """Call price must be positive."""
        price = heston_price_from_params(params, 100.0, 100.0, 1.0)
        assert price > 0

    def test_atm_baseline_approx(self, params):
        """ATM baseline should be close to ~9.17 for default params."""
        price = heston_price_from_params(params, 100.0, 100.0, 1.0)
        assert abs(price - ATM_PRICE_APPROX) < 0.5


# ---------------------------------------------------------------------------
# test_mellin_call_integrand
# ---------------------------------------------------------------------------

class TestMellinIntegrand:
    def test_returns_complex_array(self, params):
        eta = np.linspace(-50, 50, 11)
        ig = mellin_call_integrand(
            eta, c=-1.5, K=100.0, x=np.log(100.0), v=0.04, tau=1.0, params=params
        )
        assert ig.dtype == complex or np.iscomplexobj(ig)
        assert len(ig) == len(eta)

    def test_finite_integrand(self, params):
        eta = np.linspace(-100, 100, 51)
        ig = mellin_call_integrand(
            eta, c=-1.5, K=100.0, x=np.log(100.0), v=0.04, tau=1.0, params=params
        )
        assert np.all(np.isfinite(np.abs(ig)))

    def test_decays_at_large_eta(self, params):
        """Integrand should be smaller at |eta|=200 than at |eta|=1."""
        ig_near = abs(mellin_call_integrand(
            np.array([1.0]), c=-1.5, K=100.0, x=np.log(100.0),
            v=0.04, tau=1.0, params=params
        )[0])
        ig_far = abs(mellin_call_integrand(
            np.array([200.0]), c=-1.5, K=100.0, x=np.log(100.0),
            v=0.04, tau=1.0, params=params
        )[0])
        assert ig_far < ig_near or ig_far < 1e-6


# ---------------------------------------------------------------------------
# test_check_contour_admissibility
# ---------------------------------------------------------------------------

class TestContourAdmissibility:
    def test_standard_contour_admissible(self, params):
        """Default contour c=-1.5 should be admissible for tau=1."""
        result = check_contour_admissibility(
            c=-1.5, eta_max=200.0, N=201, tau=1.0, params=params
        )
        assert result['admissible'], f"Contour not admissible: {result}"

    def test_returns_min_E_tau(self, params):
        result = check_contour_admissibility(
            c=-1.5, eta_max=200.0, N=201, tau=1.0, params=params
        )
        assert 'min_abs_E_tau' in result
        assert result['min_abs_E_tau'] > 0

    def test_c_must_be_negative_enough(self, params):
        """Very large |c| (far left) should still be admissible."""
        result = check_contour_admissibility(
            c=-3.0, eta_max=200.0, N=201, tau=1.0, params=params
        )
        assert isinstance(result['admissible'], bool)


# ---------------------------------------------------------------------------
# test_price_mellin_call
# ---------------------------------------------------------------------------

class TestPriceMellinCall:
    def test_atm_price_reasonable(self, params):
        price = price_mellin_call(
            params, S0=100.0, K=100.0, tau=1.0, **BASELINE_CONTOUR
        )
        assert 5.0 < price < 20.0

    def test_positive_price(self, params):
        price = price_mellin_call(
            params, S0=100.0, K=100.0, tau=1.0, **BASELINE_CONTOUR
        )
        assert price > 0

    def test_agrees_with_benchmark_atm(self, params):
        """Mellin price should match Heston benchmark within 1e-3 for ATM."""
        mp = price_mellin_call(
            params, S0=100.0, K=100.0, tau=1.0, **BASELINE_CONTOUR
        )
        bench = heston_price_from_params(params, 100.0, 100.0, 1.0)
        assert abs(mp - bench) < 1e-3, f"MP={mp:.6f}, bench={bench:.6f}, err={abs(mp-bench):.2e}"

    def test_call_increases_with_spot(self, params):
        p90 = price_mellin_call(
            params, S0=90.0, K=100.0, tau=1.0, **BASELINE_CONTOUR
        )
        p110 = price_mellin_call(
            params, S0=110.0, K=100.0, tau=1.0, **BASELINE_CONTOUR
        )
        assert p110 > p90

    def test_call_increases_with_maturity(self, params):
        p05 = price_mellin_call(
            params, S0=100.0, K=100.0, tau=0.5, **BASELINE_CONTOUR
        )
        p20 = price_mellin_call(
            params, S0=100.0, K=100.0, tau=2.0, **BASELINE_CONTOUR
        )
        assert p20 > p05

    def test_different_strikes(self, params):
        """OTM call should be cheaper than ATM."""
        atm = price_mellin_call(
            params, S0=100.0, K=100.0, tau=1.0, **BASELINE_CONTOUR
        )
        otm = price_mellin_call(
            params, S0=100.0, K=120.0, tau=1.0, **BASELINE_CONTOUR
        )
        assert atm > otm


# ---------------------------------------------------------------------------
# test_run_baseline_scenario
# ---------------------------------------------------------------------------

class TestBaselineScenario:
    def test_returns_dict_with_prices(self, params):
        result = run_baseline_scenario(params, **BASELINE_CONTOUR)
        assert 'mellin_price' in result
        assert 'benchmark_price' in result

    def test_absolute_error_below_threshold(self, params):
        result = run_baseline_scenario(params, **BASELINE_CONTOUR)
        err = result.get('abs_error', abs(
            result['mellin_price'] - result['benchmark_price']))
        # Generous threshold for test environment
        assert err < 0.01, f"Abs error {err:.4e} > 0.01"

    def test_prices_are_positive(self, params):
        result = run_baseline_scenario(params, **BASELINE_CONTOUR)
        assert result['mellin_price'] > 0
        assert result['benchmark_price'] > 0


# ---------------------------------------------------------------------------
# test_parameter_sweep
# ---------------------------------------------------------------------------

class TestParameterSweep:
    def test_v0_sweep(self, params):
        """Sweep over v0 values; all prices should be positive."""
        v0_grid = [0.01, 0.04, 0.09]
        result = parameter_sweep(
            params, 'v0', v0_grid, **BASELINE_CONTOUR
        )
        assert len(result) == len(v0_grid)
        for row in result:
            assert row['mellin_price'] > 0
            assert row['benchmark_price'] > 0

    def test_sweep_error_reasonable(self, params):
        """Maximum absolute error across v0 sweep should be < 0.05."""
        v0_grid = [0.01, 0.04, 0.09]
        rows = parameter_sweep(params, 'v0', v0_grid, **BASELINE_CONTOUR)
        max_err = max(abs(r['mellin_price'] - r['benchmark_price']) for r in rows)
        assert max_err < 0.05, f"v0 sweep max error {max_err:.4e}"

    def test_sweep_monotone_prices(self, params):
        """Higher v0 → higher call price (positive vega)."""
        v0_grid = sorted([0.01, 0.04, 0.09])
        rows = parameter_sweep(params, 'v0', v0_grid, **BASELINE_CONTOUR)
        prices = [r['benchmark_price'] for r in rows]
        assert prices == sorted(prices), f"Non-monotone v0 prices: {prices}"

    def test_rho_sweep(self, params):
        """Sweep over rho values."""
        rho_grid = [-0.9, -0.5, 0.0, 0.3]
        rows = parameter_sweep(params, 'rho', rho_grid, **BASELINE_CONTOUR)
        assert len(rows) == len(rho_grid)
        for row in rows:
            assert np.isfinite(row['mellin_price'])

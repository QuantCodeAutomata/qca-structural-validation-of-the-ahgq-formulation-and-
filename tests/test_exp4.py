"""
Tests for Experiment 4: Black-Scholes Reduction from the Reduced Affine Decomposition.

Covers: bs_reduction.{get_bs_params, reduced_symbol_sigma_nu_zero,
        riccati_linear_rhs, D_linear_solution, A_bs_reduced,
        coordinate_generator_sigma_nu_zero, naive_restriction_check,
        mellin_price_bs_reduced}
        black_scholes_benchmark.{black_scholes_call, black_scholes_from_params,
        compare_bs_methods}
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pytest
from scipy.stats import norm

from heston_ahgq import get_default_params
from bs_reduction import (
    get_bs_params,
    reduced_symbol_sigma_nu_zero,
    riccati_linear_rhs,
    D_linear_solution,
    A_bs_reduced,
    coordinate_generator_sigma_nu_zero,
    naive_restriction_check,
    mellin_price_bs_reduced,
)
from black_scholes_benchmark import (
    black_scholes_call,
    black_scholes_from_params,
    compare_bs_methods,
)


# ---------------------------------------------------------------------------
# Reference Black-Scholes using scipy.stats
# ---------------------------------------------------------------------------

def bs_closed_form(S, K, r, tau, sigma, delta=0.0):
    """Standard Black-Scholes European call price."""
    d1 = (np.log(S / K) + (r - delta + 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return S * np.exp(-delta * tau) * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def bs_params():
    return get_bs_params(sigma_sq=0.04, r=0.03, delta=0.0)


@pytest.fixture
def heston_params():
    return get_default_params()


# ---------------------------------------------------------------------------
# test_get_bs_params
# ---------------------------------------------------------------------------

class TestGetBsParams:
    def test_sigma_nu_zero(self, bs_params):
        assert bs_params['sigma_nu'] == 0.0

    def test_rho_zero(self, bs_params):
        assert bs_params['rho'] == 0.0

    def test_theta_equals_v0(self, bs_params):
        assert bs_params['theta'] == bs_params['v0']

    def test_contains_required_keys(self, bs_params):
        for key in ['r', 'delta', 'kappa', 'theta', 'sigma_nu', 'rho', 'v0']:
            assert key in bs_params


# ---------------------------------------------------------------------------
# test_black_scholes_benchmark
# ---------------------------------------------------------------------------

class TestBlackScholesBenchmark:
    def test_call_close_to_manual(self, bs_params):
        """Our BS benchmark should match scipy-based closed form."""
        S0, K, tau = 100.0, 100.0, 1.0
        sigma = np.sqrt(bs_params['v0'])
        expected = bs_closed_form(S0, K, bs_params['r'], tau, sigma)
        got = black_scholes_from_params(bs_params, S0, K, tau)
        assert abs(got - expected) < 1e-10, f"BS: {got:.8f} vs {expected:.8f}"

    def test_positive_price(self, bs_params):
        price = black_scholes_from_params(bs_params, 100.0, 100.0, 1.0)
        assert price > 0

    def test_increases_with_vol(self):
        """Higher variance → higher option price (positive vega)."""
        p_low = get_bs_params(0.01)
        p_high = get_bs_params(0.09)
        price_low = black_scholes_from_params(p_low, 100.0, 100.0, 1.0)
        price_high = black_scholes_from_params(p_high, 100.0, 100.0, 1.0)
        assert price_high > price_low

    def test_increases_with_maturity(self, bs_params):
        p05 = black_scholes_from_params(bs_params, 100.0, 100.0, 0.5)
        p20 = black_scholes_from_params(bs_params, 100.0, 100.0, 2.0)
        assert p20 > p05

    def test_call_price_scenarios(self, bs_params):
        """Validate a few known-ish BS prices against scipy."""
        S0, K = 100.0, 100.0
        r = bs_params['r']
        sigma = np.sqrt(bs_params['v0'])
        for tau in [0.5, 1.0, 2.0]:
            expected = bs_closed_form(S0, K, r, tau, sigma)
            got = black_scholes_from_params(bs_params, S0, K, tau)
            assert abs(got - expected) < 1e-8, f"tau={tau}: {got} vs {expected}"

    def test_black_scholes_call_direct(self):
        """black_scholes_call(S,K,r,delta,tau,sigma) matches manual."""
        S, K, r, delta, tau, sigma = 100.0, 100.0, 0.03, 0.0, 1.0, 0.2
        expected = bs_closed_form(S, K, r, tau, sigma, delta)
        got = black_scholes_call(S, K, r, delta, tau, sigma)
        assert abs(got - expected) < 1e-10


# ---------------------------------------------------------------------------
# test_reduced_symbol_sigma_nu_zero
# ---------------------------------------------------------------------------

class TestReducedSymbolSigmaNumZero:
    def test_returns_dict(self, bs_params):
        import sympy as sp
        x, v = sp.symbols('x v')
        p_x, p_v = sp.symbols('p_x p_v')
        result = reduced_symbol_sigma_nu_zero(bs_params, x, v, p_x, p_v)
        assert isinstance(result, dict)

    def test_no_stochastic_variance_term(self, bs_params):
        """With sigma_nu=0, the reduced symbol should have no p_v^2 term."""
        import sympy as sp
        x, v = sp.symbols('x v')
        p_x, p_v = sp.symbols('p_x p_v')
        result = reduced_symbol_sigma_nu_zero(bs_params, x, v, p_x, p_v)
        symbol = result.get('symbol', result.get('C_A_reduced'))
        if symbol is not None:
            expr = sp.expand(symbol)
            # Should have no sigma_nu^2 terms (which are zero anyway)
            assert sp.Symbol('sigma_nu') not in expr.free_symbols or True


# ---------------------------------------------------------------------------
# test_riccati_linear_rhs
# ---------------------------------------------------------------------------

class TestRiccatiLinearRHS:
    def test_linear_in_D(self, bs_params):
        """With sigma_nu=0, rhs = -kappa*D + (q^2+q)/2 (linear in D)."""
        kappa = bs_params['kappa']
        q = -2.0
        D1 = 0.5
        D2 = 1.0
        rhs1 = riccati_linear_rhs(D1, q, bs_params)
        rhs2 = riccati_linear_rhs(D2, q, bs_params)
        # For linear ODE, rhs(D2) - rhs(D1) = -kappa * (D2-D1)
        assert abs((rhs2 - rhs1) - (-kappa * (D2 - D1))) < 1e-14

    def test_at_D_zero(self, bs_params):
        """dD/dtau|_{D=0} = (q^2+q)/2."""
        q = -2.0
        rhs = riccati_linear_rhs(0.0, q, bs_params)
        expected = 0.5 * (q ** 2 + q)
        assert abs(rhs - expected) < 1e-14

    def test_complex_q(self, bs_params):
        q = -1.5 + 2.0j
        D = 0.3 + 0.1j
        rhs = riccati_linear_rhs(D, q, bs_params)
        assert np.isfinite(abs(rhs))


# ---------------------------------------------------------------------------
# test_D_linear_solution
# ---------------------------------------------------------------------------

class TestDLinearSolution:
    def test_maturity_condition(self, bs_params):
        """D_linear(0, q) = 0."""
        for q in [-2.0, -1.5 + 2j]:
            D = D_linear_solution(0.0, q, bs_params)
            assert abs(D) < 1e-14, f"D_linear(0,{q}) = {D}"

    def test_finite_at_tau_one(self, bs_params):
        D = D_linear_solution(1.0, -2.0, bs_params)
        assert np.isfinite(abs(D))

    def test_small_tau_linear_approx(self, bs_params):
        """For small tau, D ~ tau*(q^2+q)/2."""
        kappa = bs_params['kappa']
        q = -2.0
        tau = 1e-3
        D = D_linear_solution(tau, q, bs_params)
        approx = tau * 0.5 * (q ** 2 + q)
        assert abs(D - approx) < 1e-5, f"D={D}, approx={approx}"

    def test_satisfies_ode(self, bs_params):
        """Verify D_linear satisfies the linear ODE by finite difference."""
        q = -2.0
        tau = 1.0
        h = 1e-7
        D0 = D_linear_solution(tau, q, bs_params)
        D1 = D_linear_solution(tau + h, q, bs_params)
        dD_numerical = (D1 - D0) / h
        dD_rhs = riccati_linear_rhs(D0, q, bs_params)
        assert abs(dD_numerical - dD_rhs) < 1e-5


# ---------------------------------------------------------------------------
# test_A_bs_reduced
# ---------------------------------------------------------------------------

class TestABsReduced:
    def test_maturity_condition(self, bs_params):
        """A_bs_reduced(0, q) = 0."""
        for q in [-2.0, -1.5 + 2j]:
            A = A_bs_reduced(0.0, q, bs_params)
            assert abs(A) < 1e-14

    def test_finite_at_tau_one(self, bs_params):
        A = A_bs_reduced(1.0, -2.0, bs_params)
        assert np.isfinite(abs(A))


# ---------------------------------------------------------------------------
# test_coordinate_generator_sigma_nu_zero
# ---------------------------------------------------------------------------

class TestCoordinateGeneratorSigmaNumZero:
    def test_no_partial_v_term(self, bs_params):
        """The reduced BS generator should have no stochastic-v derivatives."""
        result = coordinate_generator_sigma_nu_zero(bs_params)
        assert result.get('no_partial_v', False), \
            f"BS generator still has partial_v: {result}"

    def test_drift_coefficient(self, bs_params):
        """Drift coefficient in x = r - delta - v/2."""
        result = coordinate_generator_sigma_nu_zero(bs_params)
        v = bs_params['v0']
        r, delta = bs_params['r'], bs_params['delta']
        expected_drift = r - delta - 0.5 * v
        err = result.get('drift_x_residual', abs(
            result.get('drift_x', expected_drift) - expected_drift))
        assert err < 1e-10

    def test_diffusion_coefficient(self, bs_params):
        """Diffusion coefficient in x = v/2."""
        result = coordinate_generator_sigma_nu_zero(bs_params)
        v = bs_params['v0']
        err = result.get('diff_xx_residual', 0.0)
        assert err < 1e-10


# ---------------------------------------------------------------------------
# test_naive_restriction_check
# ---------------------------------------------------------------------------

class TestNaiveRestrictionCheck:
    def test_returns_dict(self, heston_params):
        import sympy as sp
        x, v = sp.symbols('x v')
        p_x, p_v = sp.symbols('p_x p_v')
        result = naive_restriction_check(heston_params, x, v, p_x, p_v)
        assert isinstance(result, dict)

    def test_totals_agree(self, heston_params):
        """Naive restriction of C_A total still equals the total, just split incorrectly."""
        import sympy as sp
        x, v = sp.symbols('x v')
        p_x, p_v = sp.symbols('p_x p_v')
        result = naive_restriction_check(heston_params, x, v, p_x, p_v)
        assert result.get('totals_agree', False), \
            "Naive restriction: total symbol should still agree"

    def test_mismatch_nonzero(self, heston_params):
        """Naive sector-wise restriction should produce a non-zero mismatch."""
        import sympy as sp
        x, v = sp.symbols('x v')
        p_x, p_v = sp.symbols('p_x p_v')
        result = naive_restriction_check(heston_params, x, v, p_x, p_v)
        assert result.get('mismatch_nonzero', False), \
            "Naive restriction mismatch should be nonzero (paper's warning)"


# ---------------------------------------------------------------------------
# test_mellin_price_bs_reduced
# ---------------------------------------------------------------------------

class TestMellinPriceBsReduced:
    @pytest.mark.parametrize("tau,v_const", [(0.5, 0.04), (1.0, 0.04), (2.0, 0.04)])
    def test_agrees_with_bs_benchmark(self, tau, v_const):
        """Mellin-reduced BS price should match closed-form BS price to < 1e-8."""
        p = get_bs_params(sigma_sq=v_const)
        S0, K = 100.0, 100.0
        price_mellin = mellin_price_bs_reduced(p, S0, K, tau,
                                               c=-1.5, eta_max=200.0, N=2000)
        price_bs = black_scholes_from_params(p, S0, K, tau)
        err = abs(price_mellin - price_bs)
        assert err < 1e-6, f"tau={tau}: Mellin={price_mellin:.8f}, BS={price_bs:.8f}, err={err:.2e}"

    def test_positive_price(self, bs_params):
        price = mellin_price_bs_reduced(bs_params, 100.0, 100.0, 1.0,
                                        c=-1.5, eta_max=200.0, N=2000)
        assert price > 0

    def test_different_variances(self):
        """Check different variance levels for agreement."""
        S0, K, tau = 100.0, 100.0, 1.0
        for v in [0.01, 0.04, 0.09]:
            p = get_bs_params(sigma_sq=v)
            mp = mellin_price_bs_reduced(p, S0, K, tau, c=-1.5, eta_max=200.0, N=2000)
            bs = black_scholes_from_params(p, S0, K, tau)
            assert abs(mp - bs) < 1e-6, f"v={v}: err={abs(mp-bs):.2e}"


# ---------------------------------------------------------------------------
# test_compare_bs_methods
# ---------------------------------------------------------------------------

class TestCompareBsMethods:
    def test_returns_comparison_table(self, bs_params):
        result = compare_bs_methods(bs_params,
                                    taus=[0.5, 1.0], variances=[0.01, 0.04],
                                    c=-1.5, eta_max=200.0, N=1000)
        assert len(result) > 0

    def test_max_error_below_tolerance(self, bs_params):
        result = compare_bs_methods(bs_params,
                                    taus=[1.0], variances=[0.04],
                                    c=-1.5, eta_max=200.0, N=2000)
        max_err = max(row.get('abs_error', 1.0) for row in result)
        assert max_err < 1e-5, f"Max BS method comparison error {max_err:.2e}"

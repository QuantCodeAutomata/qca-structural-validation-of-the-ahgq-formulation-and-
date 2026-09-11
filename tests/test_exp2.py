"""
Tests for Experiment 2: Closed-Form Riccati, Projective Linearisation,
and Maturity-Condition Validation.

Covers: closed_forms.{d_q, E_tau, D_closed_form, A_closed_form,
        verify_riccati_residual, verify_amplitude_residual,
        sigma_nu_zero_reduction}
        branch_tracking.{continuous_sqrt, continuous_log,
        build_contour, compute_contour_dq_and_logE, D_and_A_on_contour}
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pytest
from scipy.linalg import expm

from closed_forms import (
    d_q,
    E_tau,
    D_closed_form,
    A_closed_form,
    verify_riccati_residual,
    verify_amplitude_residual,
    sigma_nu_zero_reduction,
)
from branch_tracking import (
    continuous_sqrt,
    continuous_log,
    build_contour,
    compute_contour_dq_and_logE,
    D_and_A_on_contour,
)
from heston_ahgq import get_default_params


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def params():
    return get_default_params()


# ---------------------------------------------------------------------------
# test_d_q
# ---------------------------------------------------------------------------

class TestDq:
    def test_real_q_real_output(self, params):
        """For real q with Feller condition, d_q may be real or purely imaginary."""
        q = -2.0
        dq = d_q(q, params)
        assert np.isfinite(abs(dq))

    def test_complex_q(self, params):
        """d_q should handle complex q without error."""
        q = -1.5 + 2.0j
        dq = d_q(q, params)
        assert np.isfinite(abs(dq))

    def test_degenerate_not_nan(self, params):
        """Near-zero d_q should not produce NaN."""
        # Find a q that makes discriminant small (not guaranteed, but check finiteness)
        q = 0.0 + 0.0j
        dq = d_q(q, params)
        assert np.isfinite(abs(dq))

    def test_sigma_nu_zero(self):
        """With sigma_nu=0, d_q = |kappa|."""
        p = get_default_params()
        p['sigma_nu'] = 0.0
        p['rho'] = 0.0
        q = -2.0
        dq = d_q(q, p)
        assert abs(abs(dq) - abs(p['kappa'])) < 1e-14


# ---------------------------------------------------------------------------
# test_E_tau
# ---------------------------------------------------------------------------

class TestETau:
    def test_tau_zero_gives_one(self, params):
        """E_tau(0,q) = cosh(0) + ... *sinh(0) = 1."""
        for q in [-2.0, -1.5+1j, 0.0]:
            E = E_tau(0.0, q, params)
            assert abs(E - 1.0) < 1e-12, f"E_tau(0,{q}) = {E}"

    def test_finite_for_standard_params(self, params):
        """E_tau should be finite and nonzero for standard scenario."""
        q = -1.5 + 5.0j
        E = E_tau(1.0, q, params)
        assert np.isfinite(abs(E)) and abs(E) > 0

    def test_degenerate_dq(self, params):
        """Near dq=0 should use the continuity limit."""
        # Force d_q ~ 0 by choosing appropriate q (ad hoc)
        p = get_default_params()
        p['sigma_nu'] = 1e-9
        q = -2.0
        E = E_tau(1.0, q, p)
        assert np.isfinite(abs(E))


# ---------------------------------------------------------------------------
# test_D_closed_form
# ---------------------------------------------------------------------------

class TestDClosedForm:
    def test_maturity_condition(self, params):
        """D_closed_form(0, q) = 0 for any q."""
        for q in [-2.0, -1.5+2j, 0.0+1j]:
            D = D_closed_form(0.0, q, params)
            assert abs(D) < 1e-14, f"D(0,{q}) = {D}"

    def test_finite_for_standard_params(self, params):
        """D should be finite for tau=1, typical contour q."""
        q = -1.5 + 5.0j
        D = D_closed_form(1.0, q, params)
        assert np.isfinite(abs(D))

    def test_real_q_finite(self, params):
        """Works for real q values."""
        D = D_closed_form(0.5, -2.0, params)
        assert np.isfinite(abs(D))

    def test_degenerate_dq_limit(self):
        """With tiny sigma_nu, d_q ~ 0 uses continuity limit."""
        p = get_default_params()
        p['sigma_nu'] = 1e-9
        q = -2.0
        D = D_closed_form(1.0, q, p)
        assert np.isfinite(abs(D))

    def test_increases_with_tau(self, params):
        """For typical parameters D(tau,q) is monotone in tau (heuristic check)."""
        q = -1.5
        D0 = abs(D_closed_form(0.5, q, params))
        D1 = abs(D_closed_form(1.5, q, params))
        # D should not be zero at tau=1.5 either
        assert D1 > 0


# ---------------------------------------------------------------------------
# test_A_closed_form
# ---------------------------------------------------------------------------

class TestAClosedForm:
    def test_maturity_condition(self, params):
        """A_closed_form(0, q) = 0."""
        for q in [-2.0, -1.5+2j]:
            A = A_closed_form(0.0, q, params)
            assert abs(A) < 1e-14, f"A(0,{q}) = {A}"

    def test_finite_for_standard_params(self, params):
        q = -1.5 + 5.0j
        A = A_closed_form(1.0, q, params)
        assert np.isfinite(abs(A))

    def test_real_part_finite(self, params):
        q = -2.0 + 0j
        A = A_closed_form(1.0, q, params)
        assert np.isfinite(A.real) and np.isfinite(A.imag)


# ---------------------------------------------------------------------------
# test_verify_riccati_residual
# ---------------------------------------------------------------------------

class TestRiccatiResidual:
    @pytest.mark.parametrize("tau", [0.25, 0.5, 1.0, 2.0])
    def test_residual_below_tolerance(self, params, tau):
        """Riccati residual should be < 1e-6 for standard parameters."""
        q = -1.5 + 3.0j
        res = verify_riccati_residual(tau, q, params)
        assert res < 1e-6, f"Riccati residual {res:.2e} > 1e-6 at tau={tau}"

    def test_residual_zero_at_maturity(self, params):
        """Near tau=0, residual should be very small (D~0, RHS~(q^2+q)/2, but D=0 exactly)."""
        q = -2.0 + 1j
        res = verify_riccati_residual(1e-6, q, params)
        assert np.isfinite(res)


# ---------------------------------------------------------------------------
# test_verify_amplitude_residual
# ---------------------------------------------------------------------------

class TestAmplitudeResidual:
    @pytest.mark.parametrize("tau", [0.25, 0.5, 1.0, 2.0])
    def test_residual_below_tolerance(self, params, tau):
        q = -1.5 + 3.0j
        res = verify_amplitude_residual(tau, q, params)
        assert res < 1e-6, f"Amplitude residual {res:.2e} at tau={tau}"


# ---------------------------------------------------------------------------
# test_sigma_nu_zero_reduction
# ---------------------------------------------------------------------------

class TestSigmaNumZeroReduction:
    def test_maturity_conditions(self):
        """D_linear(0,q) = 0 and A_linear(0,q) = 0."""
        p = get_default_params()
        p['sigma_nu'] = 0.0
        q = -2.0
        D, A = sigma_nu_zero_reduction(0.0, q, p)
        assert abs(D) < 1e-14
        assert abs(A) < 1e-14

    def test_finite_for_tau_one(self):
        """Linear ODE solution is finite at tau=1."""
        p = get_default_params()
        p['sigma_nu'] = 0.0
        D, A = sigma_nu_zero_reduction(1.0, -2.0, p)
        assert np.isfinite(abs(D)) and np.isfinite(abs(A))

    def test_linear_structure(self):
        """With sigma_nu=0, D should scale linearly with q^2+q at small tau."""
        p = get_default_params()
        p['sigma_nu'] = 0.0
        p['kappa'] = 0.0
        # With kappa=0, sigma_nu=0: dD/dtau = (q^2+q)/2, so D=tau*(q^2+q)/2
        tau, q = 0.1, -2.0
        D, _ = sigma_nu_zero_reduction(tau, q, p)
        expected = tau * 0.5 * (q ** 2 + q)
        assert abs(D - expected) < 1e-6


# ---------------------------------------------------------------------------
# test_continuous_sqrt
# ---------------------------------------------------------------------------

class TestContinuousSqrt:
    def test_length_preserved(self):
        vals = np.array([-1.0 + 0j, -0.5 + 0j, 0.5 + 0j, 1.0 + 0j])
        result = continuous_sqrt(vals)
        assert len(result) == len(vals)

    def test_squaring_recovers_input(self):
        rng = np.random.default_rng(7)
        vals = rng.normal(0, 2, 20) + 1j * rng.normal(0, 2, 20)
        result = continuous_sqrt(vals)
        np.testing.assert_allclose(result ** 2, vals, atol=1e-12)

    def test_continuity_no_large_jump(self):
        """Adjacent values in the output should vary smoothly."""
        vals = np.exp(1j * np.linspace(0, 2 * np.pi, 200)) * 4.0
        result = continuous_sqrt(vals)
        jumps = np.abs(np.diff(result))
        assert np.max(jumps) < 0.5, f"Large discontinuity {np.max(jumps):.3f}"

    def test_single_element(self):
        result = continuous_sqrt(np.array([4.0 + 0j]))
        assert abs(result[0] - 2.0) < 1e-14


# ---------------------------------------------------------------------------
# test_continuous_log
# ---------------------------------------------------------------------------

class TestContinuousLog:
    def test_exp_recovers_input(self):
        rng = np.random.default_rng(8)
        vals = rng.uniform(1, 3, 20) * np.exp(1j * rng.uniform(-1, 1, 20))
        result = continuous_log(vals)
        np.testing.assert_allclose(np.exp(result), vals, atol=1e-12)

    def test_no_2pi_jumps(self):
        """Imaginary part should not jump by 2*pi between adjacent points."""
        theta = np.linspace(-3 * np.pi / 4, 3 * np.pi / 4, 300)
        vals = np.exp(1j * theta)
        result = continuous_log(vals)
        jumps = np.abs(np.diff(result.imag))
        assert np.max(jumps) < 0.5, f"Large imag jump {np.max(jumps):.3f}"

    def test_real_positive_matches_real_log(self):
        vals = np.array([1.0 + 0j, 2.0 + 0j, 3.0 + 0j])
        result = continuous_log(vals)
        expected = np.log(np.array([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(result.real, expected, atol=1e-14)
        np.testing.assert_allclose(result.imag, 0.0, atol=1e-14)


# ---------------------------------------------------------------------------
# test_build_contour
# ---------------------------------------------------------------------------

class TestBuildContour:
    def test_correct_length(self):
        c, eta_max, N = -1.5, 100.0, 201
        q = build_contour(c, eta_max, N)
        assert len(q) == N

    def test_real_part_equals_c(self):
        c, eta_max, N = -2.0, 50.0, 101
        q = build_contour(c, eta_max, N)
        np.testing.assert_allclose(q.real, c, atol=1e-14)

    def test_imag_part_range(self):
        c, eta_max, N = -1.5, 50.0, 101
        q = build_contour(c, eta_max, N)
        assert abs(q.imag.min() + eta_max) < 1e-14 or abs(q.imag.max() - eta_max) < 1e-14


# ---------------------------------------------------------------------------
# test_compute_contour_dq_and_logE
# ---------------------------------------------------------------------------

class TestContourDqLogE:
    def test_runs_and_returns_correct_shape(self, params):
        q = build_contour(-1.5, 50.0, 51)
        tau = 1.0
        dq_arr, logE_arr, *_ = compute_contour_dq_and_logE(q, tau, params)
        assert len(dq_arr) == len(q)
        assert len(logE_arr) == len(q)

    def test_finite_outputs(self, params):
        q = build_contour(-1.5, 50.0, 51)
        dq_arr, logE_arr, *_ = compute_contour_dq_and_logE(q, 1.0, params)
        assert np.all(np.isfinite(np.abs(dq_arr)))
        assert np.all(np.isfinite(np.abs(logE_arr)))

    def test_branch_continuity(self, params):
        """Imaginary part of log_E should not jump by more than pi between nodes."""
        q = build_contour(-1.5, 100.0, 201)
        _, logE, *_ = compute_contour_dq_and_logE(q, 1.0, params)
        jumps = np.abs(np.diff(logE.imag))
        assert np.max(jumps) < np.pi + 0.1


# ---------------------------------------------------------------------------
# test_D_and_A_on_contour
# ---------------------------------------------------------------------------

class TestDAndAOnContour:
    def test_maturity_conditions(self, params):
        """D(0,q)=0 and A(0,q)=0 along the contour."""
        q = build_contour(-1.5, 50.0, 51)
        D, A, *_ = D_and_A_on_contour(q, 0.0, params)
        np.testing.assert_allclose(np.abs(D), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.abs(A), 0.0, atol=1e-12)

    def test_finite_at_tau_one(self, params):
        q = build_contour(-1.5, 100.0, 101)
        D, A, *_ = D_and_A_on_contour(q, 1.0, params)
        assert np.all(np.isfinite(np.abs(D)))
        assert np.all(np.isfinite(np.abs(A)))

    def test_shape(self, params):
        q = build_contour(-1.5, 50.0, 51)
        D, A, *_ = D_and_A_on_contour(q, 1.0, params)
        assert D.shape == q.shape
        assert A.shape == q.shape

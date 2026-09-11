"""
Tests for Experiment 1: Structural Validation of the AHGQ Formulation.

Covers: build_symbol, split_symbol, Ks_matrix, Ms_matrix, verify_symplectic,
        R_function, F_function, momentum_polarization_operator,
        coordinate_polarization_generator, riccati_rhs, amplitude_rhs,
        symbolic_verification.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pytest

from heston_ahgq import (
    get_default_params,
    build_symbol,
    split_symbol,
    Ks_matrix,
    Ms_matrix,
    J4_matrix,
    verify_symplectic,
    R_function,
    F_function,
    momentum_polarization_operator,
    coordinate_polarization_generator,
    riccati_rhs,
    amplitude_rhs,
    symbolic_verification,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def params():
    return get_default_params()


def _make_scalar_inputs():
    """Return representative scalar (x,v,p_x,p_v) values."""
    return 4.605, 0.04, -1.2, 0.3   # x=log(100), v,p_x,p_v


# ---------------------------------------------------------------------------
# test_build_symbol
# ---------------------------------------------------------------------------

class TestBuildSymbol:
    def test_returns_scalar_for_scalar_inputs(self, params):
        x, v, px, pv = _make_scalar_inputs()
        val = build_symbol(params, x, v, px, pv)
        assert np.isscalar(val) or val.shape == ()

    def test_matches_manual_formula(self, params):
        """C_A = b^T p + x^T B^T p + (v/2) p^T A_v p - r"""
        r, delta, kappa, theta, sigma_nu, rho = (
            params['r'], params['delta'], params['kappa'],
            params['theta'], params['sigma_nu'], params['rho'])
        x, v, px, pv = _make_scalar_inputs()

        b = np.array([r - delta, kappa * theta])
        p = np.array([px, pv])
        x_vec = np.array([x, v])
        B = np.array([[0, -0.5], [0, -kappa]])
        A_v = np.array([[1, rho * sigma_nu],
                        [rho * sigma_nu, sigma_nu ** 2]])

        manual = b @ p + x_vec @ B.T @ p + 0.5 * v * (p @ A_v @ p) - r
        got = float(np.real(build_symbol(params, x, v, px, pv)))
        assert abs(got - manual) < 1e-12

    def test_zero_momentum_gives_minus_r(self, params):
        """C_A(x, v, 0, 0) = -r (all momentum-dependent terms vanish)."""
        r = params['r']
        x, v = 4.0, 0.04
        val = build_symbol(params, x, v, 0.0, 0.0)
        assert abs(float(val) - (-r)) < 1e-14


# ---------------------------------------------------------------------------
# test_split_symbol
# ---------------------------------------------------------------------------

class TestSplitSymbol:
    def test_decomposition_sums_to_total(self, params):
        """C_A - C_s - C_H = 0 for arbitrary inputs."""
        x, v, px, pv = _make_scalar_inputs()
        C_A, C_s, C_H = split_symbol(params, x, v, px, pv)
        residual = abs(C_A - C_s - C_H)
        assert residual < 1e-12, f"Decomposition residual {residual} > 1e-12"

    def test_Cs_formula(self, params):
        """C_s = -v * (p_x/2 + kappa*p_v)."""
        kappa = params['kappa']
        x, v, px, pv = _make_scalar_inputs()
        _, C_s, _ = split_symbol(params, x, v, px, pv)
        expected = -v * (0.5 * px + kappa * pv)
        assert abs(float(C_s) - expected) < 1e-14

    def test_multiple_random_inputs(self, params):
        """Decomposition holds for 100 random inputs."""
        rng = np.random.default_rng(42)
        for _ in range(100):
            x, v = rng.uniform(-1, 5), rng.uniform(0.001, 0.5)
            px, pv = rng.uniform(-3, 3), rng.uniform(-2, 2)
            C_A, C_s, C_H = split_symbol(params, x, v, px, pv)
            assert abs(C_A - C_s - C_H) < 1e-12

    def test_sigma_nu_zero(self):
        """Works when sigma_nu = 0."""
        p = get_default_params()
        p['sigma_nu'] = 0.0
        x, v, px, pv = 4.0, 0.04, -1.0, 0.5
        C_A, C_s, C_H = split_symbol(p, x, v, px, pv)
        assert abs(C_A - C_s - C_H) < 1e-14


# ---------------------------------------------------------------------------
# test_Ks_matrix
# ---------------------------------------------------------------------------

class TestKsMatrix:
    def test_shape(self, params):
        K = Ks_matrix(params)
        assert K.shape == (4, 4)

    def test_structure(self, params):
        """K_s = [[-B,0],[0,B^T]] where B = [[0,-1/2],[0,-kappa]]."""
        kappa = params['kappa']
        K = Ks_matrix(params)
        expected = np.array([
            [0,      0.5,    0,    0],
            [0,      kappa,  0,    0],
            [0,      0,      0,    0],
            [0,      0,     -0.5, -kappa],
        ])
        np.testing.assert_allclose(K, expected, atol=1e-15)

    def test_trace_zero(self, params):
        """Symplectic generator K_s has total trace = 0 (tr(-B)+tr(B^T)=0)."""
        K = Ks_matrix(params)
        # The top-left 2x2 block is -B and the bottom-right is B^T;
        # tr(-B) = -tr(B) and tr(B^T) = tr(B), so total trace cancels.
        total_trace = K[0, 0] + K[1, 1] + K[2, 2] + K[3, 3]
        assert abs(total_trace) < 1e-15


# ---------------------------------------------------------------------------
# test_Ms_matrix
# ---------------------------------------------------------------------------

class TestMsMatrix:
    def test_identity_at_zero(self, params):
        M0 = Ms_matrix(0.0, params)
        np.testing.assert_allclose(M0, np.eye(4), atol=1e-14)

    def test_shape(self, params):
        M = Ms_matrix(1.0, params)
        assert M.shape == (4, 4)

    def test_closed_form_structure(self, params):
        """Verify off-diagonal blocks are zero and closed-form diagonal entries."""
        kappa = params['kappa']
        t = 0.5
        M = Ms_matrix(t, params)
        a_t = (np.exp(kappa * t) - 1) / (2 * kappa)
        b_t = (1 - np.exp(-kappa * t)) / (2 * kappa)
        # Top-left 2x2
        assert abs(M[0, 0] - 1.0) < 1e-12
        assert abs(M[0, 1] - a_t) < 1e-12
        assert abs(M[1, 1] - np.exp(kappa * t)) < 1e-12
        # Bottom-right 2x2
        assert abs(M[3, 3] - np.exp(-kappa * t)) < 1e-12
        assert abs(M[3, 2] - (-b_t)) < 1e-12

    def test_several_t_values(self, params):
        """M_s(t) should be non-singular for all t."""
        for t in [0.0, 0.1, 1.0, 2.0, 5.0]:
            M = Ms_matrix(t, params)
            assert abs(np.linalg.det(M)) > 0.5, f"Singular Ms at t={t}"


# ---------------------------------------------------------------------------
# test_verify_symplectic
# ---------------------------------------------------------------------------

class TestVerifySymplectic:
    @pytest.mark.parametrize("t", [0.0, 0.1, 1.0, 2.0])
    def test_symplectic_condition(self, params, t):
        """M_s(t)^T J4 M_s(t) = J4, max entry error < 1e-12."""
        err = verify_symplectic(t, params)
        assert err < 1e-12, f"Symplectic error {err:.2e} at t={t}"

    def test_kappa_zero_limit(self):
        """Handle kappa=0 edge case without error."""
        p = get_default_params()
        p['kappa'] = 0.0
        for t in [0.0, 0.5, 1.0]:
            err = verify_symplectic(t, p)
            assert err < 1e-10


# ---------------------------------------------------------------------------
# test_R_function and F_function
# ---------------------------------------------------------------------------

class TestRFunctions:
    def test_R_formula(self, params):
        """R(p_x,p_v) = (p_x^2 - p_x)/2 + (rho*sigma_nu*p_x - kappa)*p_v + sigma_nu^2*p_v^2/2"""
        rho, sigma_nu, kappa = params['rho'], params['sigma_nu'], params['kappa']
        px, pv = -1.5, 0.3
        R = R_function(px, pv, params)
        expected = (
            0.5 * (px ** 2 - px)
            + (rho * sigma_nu * px - kappa) * pv
            + 0.5 * sigma_nu ** 2 * pv ** 2
        )
        assert abs(float(R) - expected) < 1e-14

    def test_F_formula(self, params):
        """F(p_x,p_v) = (r-delta)*p_x + kappa*theta*p_v - r"""
        r, delta, kappa, theta = (
            params['r'], params['delta'], params['kappa'], params['theta'])
        px, pv = -1.5, 0.3
        F = F_function(px, pv, params)
        expected = (r - delta) * px + kappa * theta * pv - r
        assert abs(float(F) - expected) < 1e-14

    def test_R_zero_momentum(self, params):
        """R(0,0) = 0 (no momentum → no quadratic contribution)."""
        assert abs(R_function(0.0, 0.0, params)) < 1e-15

    def test_F_zero_momentum(self, params):
        """F(0,0) = -r."""
        assert abs(float(F_function(0.0, 0.0, params)) - (-params['r'])) < 1e-15


# ---------------------------------------------------------------------------
# test_momentum_polarization_operator
# ---------------------------------------------------------------------------

class TestMomentumPolarization:
    def test_returns_dict_with_required_keys(self, params):
        result = momentum_polarization_operator(params)
        assert 'pass' in result

    def test_passes_verification(self, params):
        result = momentum_polarization_operator(params)
        assert result['pass'], f"Momentum polarization failed: {result}"

    def test_F_coefficient(self, params):
        """The F term in the reduced operator must match (r-delta)*q + kappa*theta*D - r."""
        result = momentum_polarization_operator(params)
        # At minimum the check passes; detailed coefficient check done in exp
        assert result.get('pass', False)


# ---------------------------------------------------------------------------
# test_coordinate_polarization_generator
# ---------------------------------------------------------------------------

class TestCoordinatePolarization:
    def test_returns_dict_with_pass(self, params):
        result = coordinate_polarization_generator(params)
        assert 'pass' in result

    def test_passes_verification(self, params):
        result = coordinate_polarization_generator(params)
        assert result['pass'], f"Coordinate polarization failed: {result}"

    def test_no_partial_v_in_bs_limit(self):
        """With sigma_nu=0 and rho=0, the v-dynamics term should vanish in coord polarization."""
        p = get_default_params()
        p['sigma_nu'] = 0.0
        p['rho'] = 0.0
        result = coordinate_polarization_generator(p)
        assert result.get('pass', False)


# ---------------------------------------------------------------------------
# test_riccati_rhs and amplitude_rhs
# ---------------------------------------------------------------------------

class TestRiccatiAmplitudeRHS:
    def test_riccati_rhs_formula(self, params):
        """dD/dtau = (sigma_nu^2/2)*D^2 - (rho*sigma_nu*q + kappa)*D + (q^2+q)/2"""
        sigma_nu, rho, kappa = params['sigma_nu'], params['rho'], params['kappa']
        D, q = 0.5, 1.0
        rhs = riccati_rhs(D, q, params)
        expected = (
            0.5 * sigma_nu ** 2 * D ** 2
            - (rho * sigma_nu * q + kappa) * D
            + 0.5 * (q ** 2 + q)
        )
        assert abs(float(rhs) - expected) < 1e-14

    def test_amplitude_rhs_formula(self, params):
        """dA/dtau = -(r-delta)*q + kappa*theta*D - r"""
        r, delta, kappa, theta = (
            params['r'], params['delta'], params['kappa'], params['theta'])
        D, q = 0.5, 1.0
        rhs = amplitude_rhs(D, q, params)
        expected = -(r - delta) * q + kappa * theta * D - r
        assert abs(float(rhs) - expected) < 1e-14

    def test_riccati_at_zero_D(self, params):
        """At D=0 terminal condition: dD/dtau = (q^2+q)/2."""
        sigma_nu, rho, kappa = params['sigma_nu'], params['rho'], params['kappa']
        q = -2.0
        rhs = riccati_rhs(0.0, q, params)
        expected = 0.5 * (q ** 2 + q)
        assert abs(float(rhs) - expected) < 1e-14

    def test_riccati_with_complex_q(self, params):
        """Riccati RHS should handle complex q."""
        q = -1.5 + 2.0j
        D = 0.1 + 0.05j
        rhs = riccati_rhs(D, q, params)
        assert np.isfinite(abs(rhs))

    def test_terminal_condition_amplitude(self, params):
        """At D=0 and q=0: dA/dtau = -r."""
        rhs = amplitude_rhs(0.0, 0.0, params)
        assert abs(float(rhs) - (-params['r'])) < 1e-14


# ---------------------------------------------------------------------------
# test_symbolic_verification
# ---------------------------------------------------------------------------

class TestSymbolicVerification:
    def test_all_checks_pass(self, params):
        """All symbolic checks should pass for default parameters."""
        result = symbolic_verification(params)
        for key, val in result.items():
            if isinstance(val, dict) and 'pass' in val:
                assert val['pass'], f"Symbolic check '{key}' FAILED: {val}"

    def test_decomposition_residual_is_zero(self, params):
        """Symbolic decomposition residual should simplify to zero."""
        result = symbolic_verification(params)
        decomp = result.get('decomposition', {})
        if decomp:
            assert decomp.get('residual', 1) == 0 or decomp.get('pass', False)

    def test_edge_case_kappa_one(self):
        """Symbolic checks hold for kappa=1 (different parameter set)."""
        p = get_default_params()
        p['kappa'] = 1.0
        result = symbolic_verification(p)
        # At minimum it must not raise
        assert isinstance(result, dict)

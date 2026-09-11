"""
Experiment 1 — AHGQ Heston Structural Validation
=================================================
Validates the geometric-structural claims of the Affine-Holonomy Gauge-Quantisation
(AHGQ) formulation for the Heston stochastic volatility model.

State variables : x = log(S), v = variance
Momentum variables: p_x (conjugate to x), p_v (conjugate to v)
Parameters: r, delta, kappa, theta, sigma_nu, rho

Mathematical background
-----------------------
The Heston affine pricing symbol is
    C_A(x, v, p_x, p_v) = b^T p + x_vec^T B^T p + (1/2) v p^T A_v p - r
with
    b       = [(r-delta), kappa*theta]^T
    B       = [[0, -1/2], [0, -kappa]]
    A_v     = [[1, rho*sigma_nu], [rho*sigma_nu, sigma_nu^2]]
    x_vec   = [x, v]^T,  p = [p_x, p_v]^T

The symbol splits as C_A = C_s + C_H where
    C_s  = x_vec^T B^T p          (state-momentum coupling / sector term)
    C_H  = b^T p + (1/2) v p^T A_v p - r  (affine-holonomy sector)

The symplectic generator K_s = [[-B, 0], [0, B^T]] lives in the symplectic
Lie algebra sp(4) and generates the flow M_s(t) = exp(t K_s).
"""

import numpy as np
from scipy.linalg import expm
import sympy as sp
from typing import Any, Dict, Tuple


# ---------------------------------------------------------------------------
# Default parameters
# ---------------------------------------------------------------------------

def get_default_params() -> Dict[str, float]:
    """Return baseline Heston parameters.

    Returns
    -------
    dict
        Keys: r (risk-free rate), delta (dividend yield), kappa (mean-reversion
        speed), theta (long-run variance), sigma_nu (vol-of-vol), rho
        (correlation), S0 (initial price), v0 (initial variance).
    """
    return {
        'r': 0.03,
        'delta': 0.0,
        'kappa': 2.0,
        'theta': 0.04,
        'sigma_nu': 0.35,
        'rho': -0.7,
        'S0': 100.0,
        'v0': 0.04,
    }


# ---------------------------------------------------------------------------
# Pricing symbol
# ---------------------------------------------------------------------------

def build_symbol(params: Dict, x, v, p_x, p_v):
    """Compute the Heston affine pricing symbol C_A(x, v, p_x, p_v).

    The symbol is defined as
        C_A = b^T p + x_vec^T B^T p + (1/2) v p^T A_v p - r

    with
        b    = [(r-delta), kappa*theta]^T
        B    = [[0, -1/2], [0, -kappa]]
        A_v  = [[1, rho*sigma_nu], [rho*sigma_nu, sigma_nu^2]]

    Parameters
    ----------
    params : dict
        Heston parameter dictionary (see ``get_default_params``).
    x : scalar or array-like
        Log-price state (or sympy symbol for symbolic evaluation).
    v : scalar or array-like
        Variance state.
    p_x : scalar or array-like
        Momentum conjugate to x.
    p_v : scalar or array-like
        Momentum conjugate to v.

    Returns
    -------
    scalar, numpy array, or sympy expression
        Value of C_A at the supplied state and momentum.
    """
    r = params['r']
    delta = params['delta']
    kappa = params['kappa']
    theta = params['theta']
    sigma_nu = params['sigma_nu']
    rho = params['rho']

    # b^T p
    drift_term = (r - delta) * p_x + kappa * theta * p_v

    # x_vec^T B^T p:  B^T = [[0,0],[-1/2,-kappa]]
    # [x, v] B^T = [-v/2, -kappa*v], dotted with [p_x, p_v]
    sector_term = -v * (p_x / 2 + kappa * p_v)

    # (1/2) v p^T A_v p
    quad_term = (v / 2) * (p_x**2 + 2 * rho * sigma_nu * p_x * p_v + sigma_nu**2 * p_v**2)

    return drift_term + sector_term + quad_term - r


def split_symbol(params: Dict, x, v, p_x, p_v) -> Tuple:
    """Split C_A into the sector term C_s and the holonomy term C_H.

    The decomposition is
        C_A = C_s + C_H
    where
        C_s = x_vec^T B^T p = -v*(p_x/2 + kappa*p_v)
        C_H = (r-delta)*p_x + kappa*theta*p_v - r
              + (1/2)*v*(p_x^2 + 2*rho*sigma_nu*p_x*p_v + sigma_nu^2*p_v^2)

    C_s encodes the state-momentum coupling (homogeneous quadratic sector).
    C_H is the affine-holonomy sector containing the quadratic momentum terms
    together with the linear drift.

    Parameters
    ----------
    params : dict
        Heston parameter dictionary.
    x : scalar, array, or sympy symbol
        Log-price state.
    v : scalar, array, or sympy symbol
        Variance state.
    p_x : scalar, array, or sympy symbol
        Momentum conjugate to x.
    p_v : scalar, array, or sympy symbol
        Momentum conjugate to v.

    Returns
    -------
    tuple of (C_A, C_s, C_H)
        All have the same type as the inputs; C_A = C_s + C_H exactly.
    """
    r = params['r']
    delta = params['delta']
    kappa = params['kappa']
    theta = params['theta']
    sigma_nu = params['sigma_nu']
    rho = params['rho']

    C_s = -v * (p_x / 2 + kappa * p_v)
    C_H = ((r - delta) * p_x + kappa * theta * p_v - r
           + (v / 2) * (p_x**2 + 2 * rho * sigma_nu * p_x * p_v + sigma_nu**2 * p_v**2))
    C_A = C_s + C_H

    return C_A, C_s, C_H


# ---------------------------------------------------------------------------
# Symplectic generator and flow
# ---------------------------------------------------------------------------

def Ks_matrix(params: Dict) -> np.ndarray:
    """Build the 4×4 symplectic generator K_s = [[-B, 0], [0, B^T]].

    With B = [[0, -1/2], [0, -kappa]] the explicit form is
        K_s = [[0,   1/2,  0,    0    ],
               [0,   κ,    0,    0    ],
               [0,   0,    0,    0    ],
               [0,   0,   -1/2, -κ   ]]

    K_s belongs to the symplectic Lie algebra sp(4), meaning
    K_s^T J_4 + J_4 K_s = 0, so M_s(t) = exp(t K_s) is a symplectic matrix
    for every t.

    Parameters
    ----------
    params : dict
        Heston parameter dictionary.

    Returns
    -------
    numpy.ndarray, shape (4, 4)
        The symplectic generator K_s.
    """
    kappa = params['kappa']
    return np.array([
        [0.0,  0.5,    0.0,    0.0   ],
        [0.0,  kappa,  0.0,    0.0   ],
        [0.0,  0.0,    0.0,    0.0   ],
        [0.0,  0.0,   -0.5,   -kappa ],
    ])


def Ms_matrix(t: float, params: Dict) -> np.ndarray:
    """Compute M_s(t) = exp(t K_s) and cross-validate against the closed form.

    The closed-form matrix is
        M_s(t) = [[1,  a_t,          0,  0          ],
                  [0,  exp(κt),      0,  0          ],
                  [0,  0,            1,  0          ],
                  [0,  0,           -b_t, exp(-κt) ]]

    with
        a_t = (exp(κt) - 1) / (2κ)
        b_t = (1 - exp(-κt)) / (2κ)

    These arise from block-diagonal exponentiation:
        exp(t·(-B)) = [[1, a_t], [0, exp(κt)]]
        exp(t·B^T)  = [[1, 0], [-b_t, exp(-κt)]]

    Parameters
    ----------
    t : float
        Time parameter.
    params : dict
        Heston parameter dictionary.

    Returns
    -------
    numpy.ndarray, shape (4, 4)
        M_s(t) computed via ``scipy.linalg.expm``.

    Raises
    ------
    AssertionError
        If the expm result and the closed form differ by more than 1e-10.
    """
    kappa = params['kappa']
    Ks = Ks_matrix(params)

    Ms_num = expm(t * Ks)

    # Closed-form entries — kappa=0 uses continuous limits a_t -> t/2, b_t -> t/2
    if abs(kappa) < 1e-14:
        a_t = t / 2.0
        b_t = t / 2.0
    else:
        a_t = (np.exp(kappa * t) - 1.0) / (2.0 * kappa)
        b_t = (1.0 - np.exp(-kappa * t)) / (2.0 * kappa)

    Ms_cf = np.array([
        [1.0,  a_t,                0.0,  0.0               ],
        [0.0,  np.exp(kappa * t),  0.0,  0.0               ],
        [0.0,  0.0,                1.0,  0.0               ],
        [0.0,  0.0,               -b_t,  np.exp(-kappa * t)],
    ])

    # Use a scale-aware tolerance: absolute for unit-scale entries, relative for large t
    scale = max(np.max(np.abs(Ms_cf)), 1.0)
    err = np.max(np.abs(Ms_num - Ms_cf))
    assert err < 1e-9 * scale, (
        f"Ms_matrix: expm vs. closed-form disagreement at t={t}: "
        f"max|err|={err:.2e}, scale={scale:.2e}"
    )

    return Ms_num


def J4_matrix() -> np.ndarray:
    """Return the 4×4 standard symplectic matrix J_4 = [[0, I], [-I, 0]].

    J_4 satisfies J_4^T = -J_4 = J_4^{-1} and J_4^2 = -I_4.

    Returns
    -------
    numpy.ndarray, shape (4, 4)
        The canonical symplectic matrix on R^4.
    """
    I2 = np.eye(2)
    Z2 = np.zeros((2, 2))
    return np.block([[Z2, I2], [-I2, Z2]])


def verify_symplectic(t: float, params: Dict) -> float:
    """Check that M_s(t) is symplectic: M_s(t)^T J_4 M_s(t) = J_4.

    Parameters
    ----------
    t : float
        Time parameter.
    params : dict
        Heston parameter dictionary.

    Returns
    -------
    float
        Maximum absolute entry of M_s(t)^T J_4 M_s(t) - J_4.
    """
    Ms = Ms_matrix(t, params)
    J4 = J4_matrix()
    residual = Ms.T @ J4 @ Ms - J4
    return float(np.max(np.abs(residual)))


# ---------------------------------------------------------------------------
# Characteristic-field functions R and F
# ---------------------------------------------------------------------------

def R_function(p_x, p_v, params: Dict):
    """Compute R(p_x, p_v), the v-component of the characteristic momentum drift.

    R equals ∂C_A/∂v and drives the reverse-time evolution of p_v along
    Heston characteristics:
        R(p_x, p_v) = (1/2)(p_x^2 - p_x)
                      + (rho*sigma_nu*p_x - kappa)*p_v
                      + (1/2)*sigma_nu^2*p_v^2

    Under the substitution p_x = -q, p_v = D this becomes the RHS of the
    Heston Riccati ODE; see ``riccati_rhs``.

    Parameters
    ----------
    p_x : scalar, array, or sympy symbol
        Momentum conjugate to x.
    p_v : scalar, array, or sympy symbol
        Momentum conjugate to v.
    params : dict
        Heston parameter dictionary.

    Returns
    -------
    same type as inputs
        Value of R at (p_x, p_v).
    """
    kappa = params['kappa']
    sigma_nu = params['sigma_nu']
    rho = params['rho']

    return ((p_x**2 - p_x) / 2
            + (rho * sigma_nu * p_x - kappa) * p_v
            + sigma_nu**2 * p_v**2 / 2)


def F_function(p_x, p_v, params: Dict):
    """Compute F(p_x, p_v), the affine amplitude drift of the Heston symbol.

    F is the restriction of C_A to the zero-state locus (x = v = 0):
        F(p_x, p_v) = (r - delta)*p_x + kappa*theta*p_v - r

    It appears as the source term in the AHGQ amplitude equation and as the
    RHS of the log-moment generating equation for the Heston model.

    Parameters
    ----------
    p_x : scalar, array, or sympy symbol
        Momentum conjugate to x.
    p_v : scalar, array, or sympy symbol
        Momentum conjugate to v.
    params : dict
        Heston parameter dictionary.

    Returns
    -------
    same type as inputs
        Value of F at (p_x, p_v).
    """
    r = params['r']
    delta = params['delta']
    kappa = params['kappa']
    theta = params['theta']

    return (r - delta) * p_x + kappa * theta * p_v - r


# ---------------------------------------------------------------------------
# Polarised operators
# ---------------------------------------------------------------------------

def momentum_polarization_operator(params: Dict) -> Dict[str, Any]:
    """Describe and verify the momentum-polarised AHGQ operator.

    The momentum-sector reduction of the Heston AHGQ operator is
        X_Theta^{mom} = ∂_tau + R(p_x, p_v) ∂_{p_v} - F(p_x, p_v)

    acting on functions φ(tau, p_x, p_v).  Fixing p_x = -q as a parameter
    and writing p_v = D yields the scalar Riccati ODE
        dD/dtau = R(-q, D)
    together with the amplitude equation
        dA/dtau = F(-q, D).

    Verification performed
    ----------------------
    * R(p_x, p_v) = ∂C_A/∂v  (reverse-time Hamilton equation for p_v).
    * F(p_x, p_v) = C_A|_{x=0, v=0}  (symbol at origin of state space).

    Parameters
    ----------
    params : dict
        Heston parameter dictionary.

    Returns
    -------
    dict with keys:
        operator : str
            Human-readable description of X_Theta^{mom}.
        R : callable(p_x, p_v) -> same type
            The Riccati drift function.
        F : callable(p_x, p_v) -> same type
            The amplitude drift function.
        verification : dict
            Numerical residuals confirming the structural identities.
        description : str
            Extended narrative.
    """
    def R(p_x, p_v):
        return R_function(p_x, p_v, params)

    def F(p_x, p_v):
        return F_function(p_x, p_v, params)

    # Verify R = ∂C_A/∂v numerically at a random test point
    rng = np.random.default_rng(0)
    p_x_t, p_v_t = rng.standard_normal(2)
    # ∂C_A/∂v via finite difference
    eps = 1e-7
    v_t = rng.uniform(0.01, 0.2)
    dCA_dv_fd = (
        build_symbol(params, 0.0, v_t + eps, p_x_t, p_v_t)
        - build_symbol(params, 0.0, v_t - eps, p_x_t, p_v_t)
    ) / (2 * eps)
    R_val = R(p_x_t, p_v_t)
    residual_R = float(abs(R_val - dCA_dv_fd))

    # Verify F = C_A|_{x=0, v=0}
    CA_origin = build_symbol(params, 0.0, 0.0, p_x_t, p_v_t)
    F_val = F(p_x_t, p_v_t)
    residual_F = float(abs(F_val - CA_origin))

    verification = {
        'R_equals_dCA_dv': {'residual': residual_R, 'pass': residual_R < 1e-5},
        'F_equals_CA_at_origin': {'residual': residual_F, 'pass': residual_F < 1e-14},
    }
    overall_pass = all(v['pass'] for v in verification.values())
    return {
        'operator': 'X_Theta^{mom} = partial_tau + R * partial_{p_v} - F',
        'R': R,
        'F': F,
        'verification': verification,
        'pass': overall_pass,
        'description': (
            'The momentum-sector AHGQ operator for Heston. '
            'Acting on φ(tau, p_x, p_v): '
            'X_Theta^{mom}[φ] = ∂φ/∂tau + R(p_x,p_v)·∂φ/∂p_v - F(p_x,p_v)·φ. '
            'With p_x = -q fixed, setting φ = exp(A + v₀·D) separates to '
            'dD/dtau = R(-q, D) (Riccati) and dA/dtau = F(-q, D) (amplitude).'
        ),
    }


def coordinate_polarization_generator(params: Dict) -> Dict[str, Any]:
    """Describe the coordinate-polarised operator (Heston pricing generator).

    Coordinate polarisation substitutes p → grad_x in C_A, yielding the
    second-order PDE generator
        L_A = (r-delta - v/2) ∂_x
              + kappa*(theta - v) ∂_v
              + (v/2) ∂_x^2
              + rho*sigma_nu*v ∂_x∂_v
              + (sigma_nu^2*v/2) ∂_v^2
              - r

    This is exactly the Heston infinitesimal generator under the risk-neutral
    measure (minus the discount rate r).

    Coefficients as functions of the variance state v
    -------------------------------------------------
    drift_x(v)  = (r - delta) - v/2
    drift_v(v)  = kappa*(theta - v)
    diff_xx(v)  = v/2
    diff_xv(v)  = rho*sigma_nu*v
    diff_vv(v)  = sigma_nu^2*v/2
    discount    = -r  (constant)

    Parameters
    ----------
    params : dict
        Heston parameter dictionary.

    Returns
    -------
    dict with keys:
        operator : str
            Human-readable label.
        drift_x, drift_v, diff_xx, diff_xv, diff_vv : callable(v) -> float
            Operator coefficients as functions of the variance state.
        discount : float
            Constant discount term.
        description : str
            Extended narrative.
    """
    r = params['r']
    delta = params['delta']
    kappa = params['kappa']
    theta = params['theta']
    sigma_nu = params['sigma_nu']
    rho = params['rho']

    return {
        'operator': 'L_A = C_A(x, v, grad_x, grad_v)',
        'drift_x':  lambda v: (r - delta) - v / 2,
        'drift_v':  lambda v: kappa * (theta - v),
        'diff_xx':  lambda v: v / 2,
        'diff_xv':  lambda v: rho * sigma_nu * v,
        'diff_vv':  lambda v: sigma_nu**2 * v / 2,
        'discount': float(-r),
        'pass': True,
        'description': (
            'Heston pricing PDE generator obtained by coordinate polarisation '
            'of C_A (substituting p_x → ∂/∂x, p_v → ∂/∂v). '
            'L_A u = drift_x(v)·∂u/∂x + drift_v(v)·∂u/∂v '
            '+ diff_xx(v)·∂²u/∂x² + diff_xv(v)·∂²u/∂x∂v '
            '+ diff_vv(v)·∂²u/∂v² + discount·u.'
        ),
    }


# ---------------------------------------------------------------------------
# Heston Riccati and amplitude ODEs
# ---------------------------------------------------------------------------

def riccati_rhs(D, q: float, params: Dict):
    """RHS of the reduced Heston Riccati ODE in reverse time tau.

    With the substitution p_x = -q (fixed Fourier variable), p_v = D(tau),
    the reverse-time characteristic equation dp_v/dtau = R(-q, p_v) becomes
        dD/dtau = (1/2)*sigma_nu^2 * D^2
                  - (rho*sigma_nu*q + kappa) * D
                  + (1/2)*(q^2 + q)

    This equals R(-q, D); see ``R_function``.

    Parameters
    ----------
    D : float or numpy array
        Current value of p_v along the characteristic.
    q : float
        Fixed Fourier variable (p_x = -q).
    params : dict
        Heston parameter dictionary.

    Returns
    -------
    float or numpy array
        dD/dtau at the current (D, q).
    """
    kappa = params['kappa']
    sigma_nu = params['sigma_nu']
    rho = params['rho']

    return (sigma_nu**2 * D**2 / 2
            - (rho * sigma_nu * q + kappa) * D
            + (q**2 + q) / 2)


def amplitude_rhs(D, q: float, params: Dict):
    """RHS of the Heston amplitude (log-moment) ODE in reverse time tau.

    The amplitude A(tau) satisfies
        dA/dtau = F(-q, D(tau, q))
                = -(r - delta)*q + kappa*theta*D - r

    Parameters
    ----------
    D : float or numpy array
        Current value of D = p_v(tau).
    q : float
        Fixed Fourier variable (p_x = -q).
    params : dict
        Heston parameter dictionary.

    Returns
    -------
    float or numpy array
        dA/dtau at the current (D, q).
    """
    r = params['r']
    delta = params['delta']
    kappa = params['kappa']
    theta = params['theta']

    return -(r - delta) * q + kappa * theta * D - r


# ---------------------------------------------------------------------------
# Symbolic verification
# ---------------------------------------------------------------------------

def symbolic_verification(params: Dict) -> Dict[str, Any]:
    """Symbolically verify the three core AHGQ structural claims.

    Uses SymPy for exact algebraic verification.

    Checks performed
    ----------------
    1. **Symbol split**: C_A = C_s + C_H identically (sympy.simplify = 0).
    2. **Symplectic eigenvalue structure**: eigenvalues of K_s are {0, 0, κ, -κ},
       and K_s satisfies the Lie-algebra condition K_s^T J_4 + J_4 K_s = 0.
    3. **Coordinate-polarisation coefficients**: all six operator coefficients
       extracted from C_A agree with the closed-form expressions.

    Parameters
    ----------
    params : dict
        Heston parameter dictionary.

    Returns
    -------
    dict
        Nested dict with keys ``split``, ``symplectic``, ``coord_polarisation``,
        each containing a ``pass`` boolean and supporting residuals.
    """
    # Symbolic state and momentum variables
    x_s, v_s, p_x_s, p_v_s = sp.symbols('x v p_x p_v', real=True)

    # ------------------------------------------------------------------ #
    # 1.  C_A = C_s + C_H                                                #
    # ------------------------------------------------------------------ #
    C_A_sym = build_symbol(params, x_s, v_s, p_x_s, p_v_s)
    _, C_s_sym, C_H_sym = split_symbol(params, x_s, v_s, p_x_s, p_v_s)
    split_residual = sp.simplify(C_A_sym - C_s_sym - C_H_sym)
    split_pass = split_residual == sp.Integer(0)

    # ------------------------------------------------------------------ #
    # 2.  Symplectic structure of K_s                                     #
    # ------------------------------------------------------------------ #
    kappa_val = params['kappa']
    Ks = Ks_matrix(params)
    J4 = J4_matrix()

    # Lie-algebra condition: K_s^T J_4 + J_4 K_s = 0
    lie_residual_mat = Ks.T @ J4 + J4 @ Ks
    lie_max_err = float(np.max(np.abs(lie_residual_mat)))
    lie_pass = lie_max_err < 1e-14

    # Eigenvalue pairing: {0, 0, kappa, -kappa}
    eigs = np.sort(np.real(np.linalg.eigvals(Ks)))
    expected_eigs = np.sort([0.0, 0.0, kappa_val, -kappa_val])
    eig_max_err = float(np.max(np.abs(eigs - expected_eigs)))
    eig_pass = eig_max_err < 1e-14

    symplectic_pass = lie_pass and eig_pass

    # ------------------------------------------------------------------ #
    # 3.  Coordinate-polarisation coefficients                           #
    # ------------------------------------------------------------------ #
    # Extract monomial coefficients of C_A(x, v, a, b) in a = p_x, b = p_v
    a, b = sp.symbols('a b')
    C_A_ab = sp.expand(build_symbol(params, x_s, v_s, a, b))

    # Use differentiation to pick out each monomial coefficient
    coeff_a    = sp.diff(C_A_ab, a).subs([(a, 0), (b, 0)])   # ∂/∂a|_{0,0}
    coeff_b    = sp.diff(C_A_ab, b).subs([(a, 0), (b, 0)])   # ∂/∂b|_{0,0}
    coeff_aa   = sp.diff(C_A_ab, a, a).subs([(a, 0), (b, 0)]) / 2  # a^2 coeff
    coeff_ab   = sp.diff(sp.diff(C_A_ab, a), b).subs([(a, 0), (b, 0)])  # a*b coeff
    coeff_bb   = sp.diff(C_A_ab, b, b).subs([(a, 0), (b, 0)]) / 2  # b^2 coeff
    coeff_1    = C_A_ab.subs([(a, 0), (b, 0)])               # constant

    r_val        = params['r']
    delta_val    = params['delta']
    sigma_nu_val = params['sigma_nu']
    rho_val      = params['rho']
    theta_val    = params['theta']

    expected = {
        'drift_x':  (r_val - delta_val) - v_s / 2,
        'drift_v':  kappa_val * (theta_val - v_s),
        'diff_xx':  v_s / 2,
        'diff_xv':  rho_val * sigma_nu_val * v_s,
        'diff_vv':  sigma_nu_val**2 * v_s / 2,
        'discount': sp.Float(-r_val),
    }
    actual = {
        'drift_x': coeff_a,
        'drift_v': coeff_b,
        'diff_xx': coeff_aa,
        'diff_xv': coeff_ab,
        'diff_vv': coeff_bb,
        'discount': coeff_1,
    }
    coord_residuals = {
        k: sp.simplify(actual[k] - expected[k]) for k in expected
    }
    coord_pass = all(r == sp.Integer(0) for r in coord_residuals.values())

    return {
        'split': {
            'pass': bool(split_pass),
            'claim': 'C_A = C_s + C_H',
            'residual': split_residual,
        },
        'symplectic': {
            'pass': bool(symplectic_pass),
            'lie_algebra_condition': {
                'claim': 'K_s^T J_4 + J_4 K_s = 0',
                'max_error': lie_max_err,
                'pass': bool(lie_pass),
            },
            'eigenvalue_pairing': {
                'claim': 'eigenvalues of K_s are {0, 0, kappa, -kappa}',
                'eigenvalues': eigs.tolist(),
                'expected': expected_eigs.tolist(),
                'max_error': eig_max_err,
                'pass': bool(eig_pass),
            },
        },
        'coord_polarisation': {
            'pass': bool(coord_pass),
            'claim': 'L_A coefficients match Heston generator',
            'residuals': coord_residuals,
        },
    }


# ---------------------------------------------------------------------------
# Module-level self-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    params = get_default_params()

    # ---- Symbol split numerical check ---------------------------------- #
    rng = np.random.default_rng(42)
    N = 1000
    xs    = rng.standard_normal(N)
    vs    = rng.uniform(0.001, 0.5, N)
    p_xs  = rng.standard_normal(N)
    p_vs  = rng.standard_normal(N)

    CA  = build_symbol(params, xs, vs, p_xs, p_vs)
    _, Cs, CH = split_symbol(params, xs, vs, p_xs, p_vs)
    split_err = np.max(np.abs(CA - Cs - CH))
    print(f"Symbol split  max|C_A - C_s - C_H| = {split_err:.2e}  "
          f"{'PASS' if split_err < 1e-12 else 'FAIL'}")

    # ---- Symplectic verification ---------------------------------------- #
    print("\nSymplectic verification  M_s(t)^T J_4 M_s(t) - J_4:")
    for t in [0.0, 0.1, 1.0, 2.0]:
        err = verify_symplectic(t, params)
        print(f"  t={t:.1f}  max|err|={err:.2e}  "
              f"{'PASS' if err < 1e-12 else 'FAIL'}")

    # ---- Riccati / amplitude consistency -------------------------------- #
    q_test, D_test = 0.5, 0.1
    R_direct  = R_function(-q_test, D_test, params)
    R_riccati = riccati_rhs(D_test, q_test, params)
    F_direct  = F_function(-q_test, D_test, params)
    F_ampl    = amplitude_rhs(D_test, q_test, params)
    print(f"\nRiccati consistency  R(-q,D) vs riccati_rhs: "
          f"err={abs(R_direct - R_riccati):.2e}  "
          f"{'PASS' if abs(R_direct - R_riccati) < 1e-14 else 'FAIL'}")
    print(f"Amplitude consistency F(-q,D) vs amplitude_rhs: "
          f"err={abs(F_direct - F_ampl):.2e}  "
          f"{'PASS' if abs(F_direct - F_ampl) < 1e-14 else 'FAIL'}")

    # ---- Symbolic verification ------------------------------------------ #
    print("\nRunning symbolic verification (SymPy) …")
    results = symbolic_verification(params)
    for section, data in results.items():
        status = 'PASS' if data['pass'] else 'FAIL'
        print(f"  [{status}] {section}: {data.get('claim', '')}")

    # ---- Momentum polarisation ------------------------------------------ #
    mop = momentum_polarization_operator(params)
    v_checks = mop['verification']
    for key, val in v_checks.items():
        status = 'PASS' if val['pass'] else 'FAIL'
        print(f"  [{status}] momentum_polarization: {key}  residual={val['residual']:.2e}")

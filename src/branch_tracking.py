import numpy as np
from typing import Dict, Tuple, List

from closed_forms import E_tau, D_closed_form, A_closed_form


def continuous_sqrt(values: np.ndarray, anchor_index: int = 0) -> np.ndarray:
    """
    Compute continuous square root along a contour.
    At each node, choose between raw_sqrt and -raw_sqrt based on
    which is closer to the previous selected value.
    anchor_index: index to use for anchoring (typically center of contour).
    Returns array of complex square roots with continuous branch.
    """
    N = len(values)
    result = np.empty(N, dtype=complex)
    result[anchor_index] = np.sqrt(values[anchor_index])

    # Propagate forward from anchor
    for j in range(anchor_index + 1, N):
        raw = np.sqrt(values[j])
        result[j] = raw if abs(raw - result[j - 1]) <= abs(-raw - result[j - 1]) else -raw

    # Propagate backward from anchor
    for j in range(anchor_index - 1, -1, -1):
        raw = np.sqrt(values[j])
        result[j] = raw if abs(raw - result[j + 1]) <= abs(-raw - result[j + 1]) else -raw

    return result


def continuous_log(values: np.ndarray, anchor_index: int = 0) -> np.ndarray:
    """
    Compute continuous complex logarithm along a contour.
    Start with principal log at anchor, then add integer multiples of 2*pi*i
    to minimize discontinuity relative to previous log value.
    Returns array of complex logs with continuous branch.
    """
    N = len(values)
    result = np.empty(N, dtype=complex)
    result[anchor_index] = np.log(values[anchor_index])

    two_pi = 2.0 * np.pi

    # Propagate forward from anchor
    for j in range(anchor_index + 1, N):
        log_raw = np.log(values[j])
        n = round((result[j - 1] - log_raw).imag / two_pi)
        result[j] = log_raw + 1j * two_pi * n

    # Propagate backward from anchor
    for j in range(anchor_index - 1, -1, -1):
        log_raw = np.log(values[j])
        n = round((result[j + 1] - log_raw).imag / two_pi)
        result[j] = log_raw + 1j * two_pi * n

    return result


def build_contour(c: float, eta_max: float, N: int) -> np.ndarray:
    """
    Build vertical Bromwich contour q = c + i*eta for eta in [-eta_max, eta_max].
    N is the number of nodes. Returns complex array q_j.
    """
    eta = np.linspace(-eta_max, eta_max, N)
    return c + 1j * eta


def compute_contour_dq_and_logE(
    contour: np.ndarray,
    tau: float,
    params: Dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Compute d_q and log(E_tau(q)) along the contour with continuous branches.
    anchor_index = N//2 (center, where eta=0 or closest).
    Returns (dq_arr, logE_arr, E_arr, min_abs_E, max_adjacent_jump_logE).
    """
    kappa = params['kappa']
    rho = params['rho']
    sigma_nu = params['sigma_nu']

    N = len(contour)
    anchor_index = N // 2

    # d_q^2 is analytic in q; apply continuous_sqrt for branch tracking
    beta_arr = kappa + rho * sigma_nu * contour
    dq_sq = beta_arr ** 2 - sigma_nu ** 2 * (contour ** 2 + contour)
    dq_arr = continuous_sqrt(dq_sq, anchor_index)

    # E_tau is invariant under d_q -> -d_q, so compute with principal sqrt via E_tau()
    E_arr = np.array([E_tau(tau, q, params) for q in contour], dtype=complex)

    # Track log(E_tau) continuously — this is where branch winding matters for A_cf
    logE_arr = continuous_log(E_arr, anchor_index)

    min_abs_E = float(np.min(np.abs(E_arr)))
    max_adjacent_jump_logE = float(np.max(np.abs(np.diff(logE_arr)))) if N > 1 else 0.0

    return dq_arr, logE_arr, E_arr, min_abs_E, max_adjacent_jump_logE


def D_and_A_on_contour(
    contour: np.ndarray,
    tau: float,
    params: Dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Evaluate D(tau,q) and A(tau,q) along the full contour with continuous branches.
    Returns (D_arr, A_arr, dq_arr, logE_arr, min_abs_E, max_jump).
    """
    dq_arr, logE_arr, E_arr, min_abs_E, max_jump = compute_contour_dq_and_logE(
        contour, tau, params
    )

    N = len(contour)
    D_arr = np.empty(N, dtype=complex)
    A_arr = np.empty(N, dtype=complex)

    for j, q in enumerate(contour):
        D_arr[j] = D_closed_form(tau, q, params, dq=dq_arr[j])
        A_arr[j] = A_closed_form(tau, q, params, log_E=logE_arr[j], dq=dq_arr[j])

    return D_arr, A_arr, dq_arr, logE_arr, min_abs_E, max_jump

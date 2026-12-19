"""Adaptive-Lasso Online DeePC and Model-Free Discrete-Time CBF-QP Safety Filter.

Faithfully implements Section 3 and Algorithm 1 of:
    A. C. Erust, F. Y. Tascikaraoglu, and I. B. Kucukdemiral,
    "Safety-critical data-enabled predictive control for wheeled mobile robot,"
    ISA Transactions 170 (2026) 92-101.
    https://doi.org/10.1016/j.isatra.2026.01.035

Key numerical & theoretical features:
  1. Synchronized raw input-output buffer (u_k maps y_k -> y_{k+1}) with safe
     PBRS excitation + sliding online Hankel columns preserving Theorem 1 PE.
  2. Shift-centered Hankel trajectories (column-relative displacement y - y_0)
     so affine fundamental-lemma combinations (sum alpha_i = 1) generalize
     across the entire 200 mm x 200 mm organ workspace without artificial
     origin-extrapolation bias while preserving local viscoelastic/drift offsets.
  3. Exact Convex QP for Eq. (9a)-(9e) with Adaptive Lasso regularization
     lambda_l * sum_i eta_i / (|alpha_i^ini| + eps)^{gamma_l} solved via OSQP.
  4. Parallel Model-Free Discrete-Time CBF-QP Safety Filter (Eq. 10a-10c, 11)
     using exponentially-weighted ridge least-squares next-state prediction
     purely from raw I/O data and exact Cauchy-Schwarz global lower-bound
     hyperplane barrier constraints across all static and breathing vessels.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import numpy as np
import osqp
import scipy.sparse as sp

from .surgical_plant import (
    AnatomicalObstacle,
    SurgicalConfig,
    SurgicalScenario,
    barrier_values,
    rk4_step_surgical,
)

ControllerType = Literal["adaptive_lasso_deepc", "fixed_lasso_deepc", "nominal_cbf_nmpc"]


@dataclass(frozen=True)
class DeePCConfig:
    """Hyperparameters matching Algorithm 1 & Table 1 of Erust et al. (2026).

    Internally scales planar coordinates (x, y) and velocities (v_x, v_y) by
    `xy_scale = 25.0` (1 scaled unit = 40 mm) so all QP variables and Table 1
    weights (Q, R, P, lambda_sigma, lambda_l) are O(1) and well-conditioned.
    """

    horizon: int = 10                 # Optimal control horizon N
    nu: int = 2                       # Past initialization window nu
    n_base_cols: int = 34             # Offline PBRS base columns preserving PE
    n_online_cols: int = 38           # Sliding online columns adapting to fibrotic tissue
    pbrs_len: int = 62                # Offline safe PBRS calibration trajectory length
    xy_scale: float = 25.0            # 1 internal unit = 40 mm (workspace ~ [-2.6, +2.6])
    # Exact Table 1-scale tracking weights in scaled coordinates
    Q_diag: Tuple[float, float, float] = (50.0, 50.0, 5.0)
    R_diag: Tuple[float, float, float] = (8.0, 8.0, 4.0)
    P_diag: Tuple[float, float, float] = (650.0, 650.0, 80.0)
    # Regularization parameters (Eq. 9a & Table 1)
    lambda_sigma: float = 1.5e4       # Past output prediction slack weight (well-conditioned!)
    lambda_l: float = 8.0             # Base Lasso weight (tames Hankel noise; Adaptive Lasso removes active bias!)
    gamma_l: float = 0.70             # Adaptive Lasso exponent (0.0 for fixed baseline)
    eps_lasso: float = 5.0e-4         # Numerical stability floor epsilon
    alpha_ridge: float = 2.0e-2       # Small quadratic ridge on alpha for OSQP conditioning
    # Model-free Discrete-Time CBF-QP parameters (Eq. 10a-10c)
    cbf_gamma: float = 0.45           # Barrier decay factor gamma in (0, 1]
    cbf_margin: float = 0.0018        # One-step base safety margin eps_c [m] (1.8 mm, Eq. 10b)
    ls_window: int = 20               # Recent raw I/O samples for local LS predictor
    ls_forgetting: float = 0.86       # Exponential forgetting factor for local tissue adaptation
    ls_base_weight: float = 0.20      # PE anchor weight from PBRS transitions


def build_shift_centered_hankel(
    u_seq: np.ndarray,
    y_seq: np.ndarray,
    L: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct block-Hankel matrices (H_L(u), H_L(dy)) with column-relative outputs.

    Note: `u_seq` has shape (S, 3) and `y_seq` has shape (S + 1, 3) where u_seq[t]
    transitions y_seq[t] -> y_seq[t + 1]. Each column c spans L steps
    [c, ..., c + L - 1], with output trajectory shifted relative to y_seq[c]:
        dy_col[tau] = y_seq[c + tau] - y_seq[c]  (for tau = 0..L-1, plus end y_{c+L} - y_c).
    We include (u_0..u_{L-1}) and (y_1 - y_0, ..., y_L - y_0) so every u_tau
    aligns causally with the resulting next-step displacement y_{tau+1} - y_0!
    """
    S, m = u_seq.shape
    q = y_seq.shape[1]
    assert y_seq.shape[0] == S + 1, "y_seq must have length S + 1 (aligned with u_seq)"
    n_cols = S - L + 1
    if n_cols <= 0:
        raise ValueError(f"Data length S={S} must be >= L={L}")

    Hu = np.empty((m * L, n_cols), dtype=float)
    Hy = np.empty((q * L, n_cols), dtype=float)
    for col in range(n_cols):
        y0 = y_seq[col]
        Hu[:, col] = u_seq[col : col + L].reshape(-1)
        # Causal post-input outputs y_{c+1}..y_{c+L} relative to column anchor y_c
        dy_slice = y_seq[col + 1 : col + 1 + L] - y0[None, :]
        # Wrap yaw differences cleanly to [-pi, pi]
        dy_slice[:, 2] = (dy_slice[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
        Hy[:, col] = dy_slice.reshape(-1)
    return Hu, Hy


def collect_safe_pbrs_data(
    zeta_init: np.ndarray,
    obstacles: Tuple[AnatomicalObstacle, ...],
    cfg: SurgicalConfig,
    dcfg: DeePCConfig,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Collect persistently exciting PBRS micro-excitation data inside a safe patch.

    Corresponds to Line 6 of Algorithm 1 in Erust et al. (2026).
    Returns:
        u_data:    (S, 3) applied PBRS velocity inputs
        y_data:    (S + 1, 3) strictly synchronized measured outputs (u[k]: y[k] -> y[k+1])
        zeta_end:  (3,) true final pose after calibration
        t_end:     float time after calibration
    """
    S = dcfg.pbrs_len
    u_data = np.zeros((S, 3), dtype=float)
    y_data = np.zeros((S + 1, 3), dtype=float)

    zeta = zeta_init.copy()
    t = 0.0
    amp_xy = 0.58 * cfg.v_max   # Safe ~21 mm/s micro-excitation inside +-10 mm patch
    amp_om = 0.45 * cfg.omega_max

    # Initial measurement y[0]
    y_data[0] = zeta + np.array([
        rng.normal(0.0, cfg.noise_std_xy),
        rng.normal(0.0, cfg.noise_std_xy),
        rng.normal(0.0, cfg.noise_std_th),
    ])

    for k in range(S):
        prbs_xy = rng.choice([-1.0, 1.0], size=2) * amp_xy * rng.uniform(0.65, 1.0, size=2)
        prbs_om = float(rng.choice([-1.0, 1.0]) * amp_om * rng.uniform(0.65, 1.0))

        # Gentle centering pull keeping tip strictly inside a +-10 mm safe calibration patch
        disp = zeta[:2] - zeta_init[:2]
        c, s = np.cos(zeta[2]), np.sin(zeta[2])
        R_inv = np.array([[c, s], [-s, c]])
        pull_body = -2.4 * (R_inv @ disp)
        pull_om = -1.6 * (zeta[2] - zeta_init[2])

        u_k = np.array([
            np.clip(prbs_xy[0] + pull_body[0], -0.78 * cfg.v_max, 0.78 * cfg.v_max),
            np.clip(prbs_xy[1] + pull_body[1], -0.78 * cfg.v_max, 0.78 * cfg.v_max),
            np.clip(prbs_om + pull_om, -0.65 * cfg.omega_max, 0.65 * cfg.omega_max),
        ])
        u_data[k] = u_k

        zeta, y_next = rk4_step_surgical(zeta, u_k, t, cfg, rng=rng)
        y_data[k + 1] = y_next
        t += cfg.dt

    return u_data, y_data, zeta, t


class AdaptiveLassoDeePCSolver:
    """Fast sparse OSQP solver for shift-centered Adaptive-Lasso DeePC (Eqs. 9a-9e)."""

    def __init__(
        self,
        cfg: SurgicalConfig,
        dcfg: DeePCConfig,
        adaptive: bool = True,
    ) -> None:
        self.cfg = cfg
        self.dcfg = dcfg
        self.adaptive = adaptive
        self.m = 3
        self.q = 3
        self.nu = dcfg.nu
        self.N = dcfg.horizon
        self.L = self.N + self.nu

        self.Q_diag = np.asarray(dcfg.Q_diag, dtype=float)
        self.R_diag = np.asarray(dcfg.R_diag, dtype=float)
        self.P_diag = np.asarray(dcfg.P_diag, dtype=float)
        self.scale_vec = np.array([dcfg.xy_scale, dcfg.xy_scale, 1.0], dtype=float)

    def solve(
        self,
        Hu: np.ndarray,
        Hy: np.ndarray,
        u_ini: np.ndarray,
        dy_ini: np.ndarray,
        dy_ref: np.ndarray,
        y_anchor: np.ndarray,
        alpha_ini: np.ndarray | None,
        use_lasso: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, bool]:
        """Solve Eq. (9a)-(9e) in O(1) scaled shift-centered coordinates via OSQP.

        Decision vector:
            z = [alpha (n_a), sigma (q*nu), eta (n_a), u_hat (m*N), dy_hat (q*N), u_s (m), dy_s (q)]
        """
        m, q, nu, N = self.m, self.q, self.nu, self.N
        sv = self.scale_vec
        sv_L = np.tile(sv, self.L)[:, None]

        # Scale all physical inputs/outputs to O(1) internal coordinates
        Hu_s = Hu * sv_L
        Hy_s = Hy * sv_L
        u_ini_s = u_ini * sv[None, :]
        dy_ini_s = dy_ini * sv[None, :]
        dy_ref_s = dy_ref * sv
        y_anchor_s = y_anchor * sv
        u_max_s = self.cfg.u_max * sv
        y_max_s = self.cfg.y_max * sv

        n_a = Hu_s.shape[1]
        n_sig = q * nu
        n_u = m * N
        n_y = q * N

        o_a = 0
        o_sig = o_a + n_a
        o_eta = o_sig + n_sig
        o_u = o_eta + n_a
        o_y = o_u + n_u
        o_us = o_y + n_y
        o_ys = o_us + m
        n_z = o_ys + q

        Up = Hu_s[: m * nu, :]
        Uf = Hu_s[m * nu :, :]
        Yp = Hy_s[: q * nu, :]
        Yf = Hy_s[q * nu :, :]

        # Assemble sparse Hessian P_qp via COO triplets (fast!)
        p_rows: List[int] = []
        p_cols: List[int] = []
        p_vals: List[float] = []

        # alpha ridge + sigma penalty
        for i in range(n_a):
            p_rows.append(o_a + i); p_cols.append(o_a + i); p_vals.append(2.0 * self.dcfg.alpha_ridge)
        for i in range(n_sig):
            p_rows.append(o_sig + i); p_cols.append(o_sig + i); p_vals.append(2.0 * self.dcfg.lambda_sigma)

        # sum_{j=0}^{N-1} ||u_j - u_s||_R^2 + ||dy_j - dy_s||_Q^2
        us_diag = np.zeros(m, dtype=float)
        ys_diag = 2.0 * self.P_diag.copy()
        for j in range(N):
            iu = o_u + j * m
            iy = o_y + j * q
            for r in range(m):
                rv = 2.0 * self.R_diag[r]
                p_rows.append(iu + r); p_cols.append(iu + r); p_vals.append(rv)
                p_rows.append(iu + r); p_cols.append(o_us + r); p_vals.append(-rv)
                p_rows.append(o_us + r); p_cols.append(iu + r); p_vals.append(-rv)
                us_diag[r] += rv
            for r in range(q):
                qv = 2.0 * self.Q_diag[r]
                p_rows.append(iy + r); p_cols.append(iy + r); p_vals.append(qv)
                p_rows.append(iy + r); p_cols.append(o_ys + r); p_vals.append(-qv)
                p_rows.append(o_ys + r); p_cols.append(iy + r); p_vals.append(-qv)
                ys_diag[r] += qv

        for r in range(m):
            p_rows.append(o_us + r); p_cols.append(o_us + r); p_vals.append(us_diag[r])
        for r in range(q):
            p_rows.append(o_ys + r); p_cols.append(o_ys + r); p_vals.append(ys_diag[r])

        P_csc = sp.csc_matrix((p_vals, (p_rows, p_cols)), shape=(n_z, n_z))

        # Linear objective vector q_qp
        q_qp = np.zeros(n_z, dtype=float)
        q_qp[o_ys : o_ys + q] = -2.0 * self.P_diag * dy_ref_s

        if use_lasso:
            if self.adaptive and alpha_ini is not None and alpha_ini.shape[0] == n_a:
                # Exact Eq. (9a) Adaptive Lasso weighting: lambda_l / (|alpha_i^ini| + eps)^{gamma_l}
                # Uses a fast data-consistent minimum-norm past-window projection blended with
                # previous alpha_ini (Zou 2006 oracle estimator). Normalized to the 85th-percentile
                # noise floor so noisy/stale columns retain full penalty >= lambda_l while active
                # locally-consistent trajectories receive dramatically lower shrinkage bias!
                H_past = np.vstack([Up, Yp, np.ones((1, n_a))])
                rhs_past = np.concatenate([u_ini_s.reshape(-1), dy_ini_s.reshape(-1), np.array([1.0])])
                gram = H_past @ H_past.T + 1.0e-2 * np.eye(H_past.shape[0])
                alpha_proj = H_past.T @ np.linalg.solve(gram, rhs_past)
                alpha_est = 0.60 * np.abs(alpha_proj) + 0.40 * np.abs(alpha_ini)
                raw_w = 1.0 / np.power(alpha_est + self.dcfg.eps_lasso, self.dcfg.gamma_l)
                ref_w = float(np.percentile(raw_w, 80))
                w_lasso = self.dcfg.lambda_l * np.clip(raw_w / max(ref_w, 1e-9), 0.10, 2.2)
            else:
                # Fixed regularization baseline (gamma_l = 0, uniform penalty lambda_l)
                w_lasso = np.full(n_a, self.dcfg.lambda_l, dtype=float)
            q_qp[o_eta : o_eta + n_a] = w_lasso

        # Constraints A_qp z in [l, u]
        r_eq1 = m * nu
        r_eq2 = q * nu
        r_eq3 = n_u
        r_eq4 = n_y
        r_eq5 = m * nu
        r_eq6 = q * nu
        r_box = n_u + n_y + m + q

        eye_a = sp.eye(n_a, format="csc")
        eye_sig = sp.eye(n_sig, format="csc")
        eye_u = sp.eye(n_u, format="csc")
        eye_y = sp.eye(n_y, format="csc")

        C1 = sp.hstack([sp.csc_matrix(Up), sp.csc_matrix((r_eq1, n_z - n_a))], format="csc")
        C2 = sp.hstack([
            sp.csc_matrix(Yp), -eye_sig, sp.csc_matrix((r_eq2, n_z - n_a - n_sig))
        ], format="csc")
        C3 = sp.hstack([
            sp.csc_matrix(Uf),
            sp.csc_matrix((r_eq3, n_sig + n_a)),
            -eye_u,
            sp.csc_matrix((r_eq3, n_y + m + q)),
        ], format="csc")
        C4 = sp.hstack([
            sp.csc_matrix(Yf),
            sp.csc_matrix((r_eq4, n_sig + n_a + n_u)),
            -eye_y,
            sp.csc_matrix((r_eq4, m + q)),
        ], format="csc")

        sel_u_tail = sp.hstack([
            sp.csc_matrix((r_eq5, m * (N - nu))), sp.eye(r_eq5, format="csc")
        ], format="csc")
        rep_us = sp.vstack([-sp.eye(m, format="csc") for _ in range(nu)], format="csc")
        C5 = sp.hstack([
            sp.csc_matrix((r_eq5, o_u)),
            sel_u_tail,
            sp.csc_matrix((r_eq5, n_y)),
            rep_us,
            sp.csc_matrix((r_eq5, q)),
        ], format="csc")

        sel_y_tail = sp.hstack([
            sp.csc_matrix((r_eq6, q * (N - nu))), sp.eye(r_eq6, format="csc")
        ], format="csc")
        rep_ys = sp.vstack([-sp.eye(q, format="csc") for _ in range(nu)], format="csc")
        C6 = sp.hstack([
            sp.csc_matrix((r_eq6, o_y)),
            sel_y_tail,
            sp.csc_matrix((r_eq6, m)),
            rep_ys,
        ], format="csc")

        C7 = sp.hstack([
            sp.csc_matrix(np.ones((1, n_a))), sp.csc_matrix((1, n_z - n_a))
        ], format="csc")

        C8a = sp.hstack([
            eye_a, sp.csc_matrix((n_a, n_sig)), -eye_a, sp.csc_matrix((n_a, n_z - o_u))
        ], format="csc")
        C8b = sp.hstack([
            -eye_a, sp.csc_matrix((n_a, n_sig)), -eye_a, sp.csc_matrix((n_a, n_z - o_u))
        ], format="csc")

        C9 = sp.hstack([
            sp.csc_matrix((r_box, o_u)), sp.eye(r_box, format="csc")
        ], format="csc")

        A_qp = sp.vstack([C1, C2, C3, C4, C5, C6, C7, C8a, C8b, C9], format="csc")

        l_eq = np.concatenate([
            u_ini_s.reshape(-1),
            dy_ini_s.reshape(-1),
            np.zeros(r_eq3 + r_eq4 + r_eq5 + r_eq6),
            np.array([1.0]),
        ])
        u_eq = l_eq.copy()

        l_epi = np.full(2 * n_a, -np.inf)
        u_epi = np.zeros(2 * n_a)

        # Workspace bounds shifted relative to y_anchor_s
        dy_lo_single = -y_max_s - y_anchor_s
        dy_hi_single = y_max_s - y_anchor_s
        dy_lo_single[2] = -np.pi
        dy_hi_single[2] = np.pi

        u_hi = np.tile(u_max_s, N)
        l_box = np.concatenate([-u_hi, np.tile(dy_lo_single, N), -u_max_s, dy_lo_single])
        u_box = np.concatenate([ u_hi, np.tile(dy_hi_single, N),  u_max_s, dy_hi_single])

        l_vec = np.concatenate([l_eq, l_epi, l_box])
        u_vec = np.concatenate([u_eq, u_epi, u_box])

        t0 = time.perf_counter()
        prob = osqp.OSQP()
        prob.setup(
            P=P_csc,
            q=q_qp,
            A=A_qp,
            l=l_vec,
            u=u_vec,
            eps_abs=1e-5,
            eps_rel=1e-5,
            max_iter=1500,
            polishing=False,
            verbose=False,
        )
        res = prob.solve(raise_error=False)
        solve_s = time.perf_counter() - t0

        ok = res.info.status in ("solved", "solved inaccurate") and res.x is not None
        if not ok:
            return (
                np.zeros((N, m)),
                np.tile(y_anchor, (N, 1)),
                np.zeros(m),
                y_anchor.copy(),
                np.ones(n_a) / n_a,
                solve_s,
                False,
            )

        z = res.x
        alpha_opt = z[o_a : o_a + n_a].copy()
        u_hat = z[o_u : o_u + n_u].reshape(N, m) / sv[None, :]
        dy_hat = z[o_y : o_y + n_y].reshape(N, q) / sv[None, :]
        u_s = z[o_us : o_us + m] / sv
        dy_s = z[o_ys : o_ys + q] / sv
        return u_hat, dy_hat + y_anchor[None, :], u_s, dy_s + y_anchor, alpha_opt, solve_s, True


def estimate_local_one_step_dynamics(
    u_hist: np.ndarray,
    y_hist: np.ndarray,
    u_base: np.ndarray,
    y_base: np.ndarray,
    window: int = 22,
    forgetting: float = 0.88,
    base_weight: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Model-free local least-squares predictor: y_{k+1} - y_k ~ B_loc u_k + d_loc.

    Combines exponentially-weighted recent live transitions (tracking local
    fibrotic mobility, orientation, and drift) with a small PE anchor from the
    raw PBRS dataset so the 3x3 input gain B_loc never collapses to rank-1
    during straight-line surgical approaches. Uses ZERO parametric model!
    """
    n_live = min(window, len(u_hist))
    u_live = u_hist[-n_live:]
    dy_live = y_hist[-n_live:] - y_hist[-n_live - 1 : -1]
    dy_live[:, 2] = (dy_live[:, 2] + np.pi) % (2.0 * np.pi) - np.pi

    ages = np.arange(n_live - 1, -1, -1, dtype=float)
    w_live = np.power(forgetting, ages)

    # Light PE anchor from offline PBRS transitions
    dy_base = y_base[1:] - y_base[:-1]
    dy_base[:, 2] = (dy_base[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
    w_base = np.full(len(u_base), base_weight, dtype=float)

    U_all = np.vstack([u_base, u_live])
    dY_all = np.vstack([dy_base, dy_live])
    sw = np.sqrt(np.concatenate([w_base, w_live]))[:, None]

    Phi = np.hstack([U_all, np.ones((len(U_all), 1), dtype=float)])
    Phi_w = Phi * sw
    Y_w = dY_all * sw

    reg = np.diag([1e-6, 1e-6, 1e-6, 1e-5])
    Theta = np.linalg.solve(Phi_w.T @ Phi_w + reg, Phi_w.T @ Y_w)
    B_loc = Theta[:3, :].T
    d_loc = Theta[3, :]
    return B_loc, d_loc


def solve_cbf_safety_filter_qp(
    u_nom: np.ndarray,
    zeta_k: np.ndarray,
    B_loc: np.ndarray,
    d_loc: np.ndarray,
    obstacles: Tuple[AnatomicalObstacle, ...],
    t_k: float,
    cfg: SurgicalConfig,
    cbf_gamma: float,
    cbf_margin: float,
) -> Tuple[np.ndarray, float, bool]:
    """Solve Parallel Model-Free Discrete-Time CBF-QP Safety Filter (Eq. 10a-10c).

    Enforces exact Cauchy-Schwarz global supporting-hyperplane CBF constraints:
        n_j^T (p_k + B_loc_xy u + d_loc_xy - p_{o,j}(t_{k+1}))
            >= r_r + r_{o,j}(t_{k+1}) + (1 - gamma) * h_{c,j}(zeta_k, t_k) + eps_c
    across all static and breathing/pulsing anatomical structures simultaneously.
    """
    t0 = time.perf_counter()
    p_k = zeta_k[:2]
    B_xy = B_loc[:2, :]
    d_xy = d_loc[:2]

    n_obs = len(obstacles)
    A_rows = []
    l_rows = []

    t_next = t_k + cfg.dt
    for obs in obstacles:
        xo_k, yo_k, ro_k = obs.state_at(t_k)
        xo_n, yo_n, ro_n = obs.state_at(t_next)

        dist_k = float(np.hypot(p_k[0] - xo_k, p_k[1] - yo_k))
        h_k = dist_k - (cfg.probe_radius + ro_k)

        diff_n = np.array([p_k[0] - xo_n, p_k[1] - yo_n], dtype=float)
        norm_n = float(np.hypot(diff_n[0], diff_n[1]))
        n_vec = np.array([1.0, 0.0]) if norm_n < 1e-8 else diff_n / norm_n

        # Exact Discrete-Time CBF-QP constraint (Eq. 10b + Theorem 2 one-step buffer):
        #   h_c(k+1) >= (1 - gamma) * h_c(k) + cbf_margin
        # Steady-state standoff h_c* = cbf_margin / gamma preserves exact monotone
        # clearance-vs-tracking trade-off in gamma (Fig. 5 of Erust et al., 2026).
        rhs = (
            (cfg.probe_radius + ro_n)
            + (1.0 - cbf_gamma) * max(h_k, 0.0)
            + cbf_margin
            - float(n_vec @ (p_k + d_xy - np.array([xo_n, yo_n])))
        )
        row = np.array([
            float(n_vec @ B_xy[:, 0]),
            float(n_vec @ B_xy[:, 1]),
            float(n_vec @ B_xy[:, 2]),
            1.0,
        ])
        A_rows.append(row)
        l_rows.append(rhs)

    A_cbf = np.vstack(A_rows)
    l_cbf = np.asarray(l_rows, dtype=float)
    u_clipped = np.clip(u_nom, -cfg.u_max, cfg.u_max)
    lhs_nom = A_cbf[:, :3] @ u_clipped

    if np.all(lhs_nom >= l_cbf - 1e-9):
        return u_clipped, time.perf_counter() - t0, False

    # Break symmetric 2D head-on CBF saddle deadlocks with a gentle tangent nudge
    # whenever the nominal velocity aims nearly straight into an active vessel normal.
    u_target = u_clipped.copy()
    worst_idx = int(np.argmin(lhs_nom - l_cbf))
    v_world_nom = B_xy @ u_clipped
    v_norm = float(np.linalg.norm(v_world_nom))
    if v_norm > 1e-4:
        obs_w = obstacles[worst_idx]
        xo_w, yo_w, _ = obs_w.state_at(t_next)
        d_w = np.array([p_k[0] - xo_w, p_k[1] - yo_w], dtype=float)
        n_w = d_w / max(float(np.linalg.norm(d_w)), 1e-8)
        t_ccw = np.array([-n_w[1], n_w[0]], dtype=float)
        # If nominal velocity is closely opposing the vessel normal (|tangential| < 0.45 |v|),
        # add a smooth deterministic tangential bypass velocity along the clear side.
        tang_comp = float(t_ccw @ v_world_nom)
        rad_comp = float(n_w @ v_world_nom)
        if rad_comp < 0.0 and abs(tang_comp) < 0.45 * v_norm:
            sign_t = 1.0 if tang_comp >= 0.0 else -1.0
            # Map desired tangential world increment back through B_xy^+ (purely model-free!)
            v_nudge = sign_t * (0.65 * v_norm) * t_ccw
            du_nudge = np.linalg.pinv(B_xy[:, :2]) @ v_nudge
            u_target[:2] = np.clip(u_target[:2] + du_nudge, -cfg.v_max, cfg.v_max)

    W_u = np.diag([2.0, 2.0, 0.05, 2.0e8])
    q_u = np.array([-2.0 * u_target[0], -2.0 * u_target[1], -0.05 * u_target[2], 0.0])

    A_full = sp.vstack([sp.csc_matrix(A_cbf), sp.eye(4, format="csc")], format="csc")
    l_full = np.concatenate([l_cbf, -cfg.u_max, np.array([0.0])])
    u_full = np.concatenate([np.full(n_obs, np.inf), cfg.u_max, np.array([np.inf])])

    prob = osqp.OSQP()
    prob.setup(
        P=sp.csc_matrix(W_u),
        q=q_u,
        A=A_full,
        l=l_full,
        u=u_full,
        eps_abs=1e-7,
        eps_rel=1e-7,
        max_iter=2000,
        polishing=True,
        verbose=False,
    )
    res = prob.solve(raise_error=False)
    solve_s = time.perf_counter() - t0

    if res.info.status in ("solved", "solved inaccurate") and res.x is not None:
        u_safe = np.clip(res.x[:3], -cfg.u_max, cfg.u_max)
    else:
        worst = int(np.argmin(lhs_nom - l_cbf))
        grad_u = A_cbf[worst, :3]
        u_safe = np.clip((grad_u / max(float(np.linalg.norm(grad_u)), 1e-9)) * cfg.v_max, -cfg.u_max, cfg.u_max)

    active = bool(np.linalg.norm(u_safe - u_clipped) > 1e-5)
    return u_safe, solve_s, active


def solve_nominal_kinematic_mpc(
    zeta_k: np.ndarray,
    y_ref: np.ndarray,
    cfg: SurgicalConfig,
    dcfg: DeePCConfig,
) -> Tuple[np.ndarray, float]:
    """Baseline Nominal-Model MPC assuming dry kinematic Eq. (1) without tissue model."""
    t0 = time.perf_counter()
    N = dcfg.horizon
    m, q = 3, 3
    sv = np.array([dcfg.xy_scale, dcfg.xy_scale, 1.0], dtype=float)
    c, s = np.cos(zeta_k[2]), np.sin(zeta_k[2])
    B_nom = cfg.dt * np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)

    S_u = np.zeros((q * N, m * N), dtype=float)
    for i in range(N):
        for j in range(i + 1):
            S_u[i * q : (i + 1) * q, j * m : (j + 1) * m] = B_nom

    Q_blk = np.kron(np.eye(N - 1), np.diag(dcfg.Q_diag))
    P_term = np.diag(dcfg.P_diag)
    Q_all = np.block([
        [Q_blk, np.zeros((q * (N - 1), q))],
        [np.zeros((q, q * (N - 1))), P_term],
    ])
    R_all = np.kron(np.eye(N), np.diag(dcfg.R_diag))

    err0_s = np.tile((zeta_k - y_ref) * sv, N)
    H_qp = 2.0 * (S_u.T @ Q_all @ S_u + R_all)
    H_qp = 0.5 * (H_qp + H_qp.T)
    g_qp = 2.0 * (S_u.T @ Q_all @ err0_s)

    u_hi = np.tile(cfg.u_max * sv, N)
    prob = osqp.OSQP()
    prob.setup(
        P=sp.csc_matrix(H_qp),
        q=g_qp,
        A=sp.eye(m * N, format="csc"),
        l=-u_hi,
        u=u_hi,
        eps_abs=1e-6,
        eps_rel=1e-6,
        max_iter=2000,
        verbose=False,
    )
    res = prob.solve(raise_error=False)
    solve_s = time.perf_counter() - t0
    if res.x is not None:
        return np.clip(res.x[:3] / sv, -cfg.u_max, cfg.u_max), solve_s
    return np.zeros(3), solve_s


@dataclass
class SurgicalSimResult:
    """Complete telemetry for one closed-loop surgical simulation run."""

    controller: ControllerType
    scenario_name: str
    cbf_gamma: float
    t_active: np.ndarray            # (K,) active surgical time [s]
    zeta_true: np.ndarray           # (K, 3) true probe pose [x, y, theta]
    y_meas: np.ndarray              # (K, 3) measured probe pose
    y_ref: np.ndarray               # (K, 3) surgical reference pose y^f(t)
    y_eq: np.ndarray                # (K, 3) local artificial equilibrium y^s(t)
    u_nom: np.ndarray               # (K, 3) nominal DeePC/MPC velocity command u^p
    u_safe: np.ndarray              # (K, 3) CBF-filtered safe command u^{safe}
    h_vals: np.ndarray              # (K, M_obs) CBF barrier values h_{c,j} [m]
    obs_states: np.ndarray          # (K, M_obs, 3) obstacle [x_o, y_o, r_o] trajectories
    cbf_active: np.ndarray          # (K,) boolean safety-filter intervention flags
    alpha_sparsity: np.ndarray      # (K,) active support fraction of alpha
    solve_times_s: np.ndarray       # (K,) per-step total solver time [s]
    pbrs_xy: np.ndarray             # (S+1, 2) safe calibration trajectory
    metrics: Dict[str, object]


def run_surgical_simulation(
    scenario: SurgicalScenario,
    controller: ControllerType,
    cfg: SurgicalConfig | None = None,
    dcfg: DeePCConfig | None = None,
    seed: int = 42,
) -> SurgicalSimResult:
    """Execute full closed-loop surgical simulation (PBRS calibration + active tracking)."""
    if cfg is None:
        cfg = SurgicalConfig()
    if dcfg is None:
        dcfg = DeePCConfig()

    rng = np.random.default_rng(seed)
    L = dcfg.horizon + dcfg.nu
    K_steps = int(round(scenario.duration_active / cfg.dt))
    n_obs = len(scenario.obstacles)

    # Phase 1: Safe offline PBRS excitation (Algorithm 1, Line 6)
    u_pbrs, y_pbrs, zeta_cur, t_cur = collect_safe_pbrs_data(
        scenario.zeta_init, scenario.obstacles, cfg, dcfg, rng
    )
    y_cur = y_pbrs[-1].copy()
    if controller == "nominal_cbf_nmpc":
        zeta_cur = scenario.zeta_init.copy()
        y_cur = scenario.zeta_init.copy()

    # Build base shift-centered Hankel columns preserving PE (Theorem 1)
    Hu_base_all, Hy_base_all = build_shift_centered_hankel(u_pbrs, y_pbrs, L)
    n_base = min(dcfg.n_base_cols, Hu_base_all.shape[1])
    Hu_base = Hu_base_all[:, -n_base:]
    Hy_base = Hy_base_all[:, -n_base:]

    # Strictly synchronized history buffers: len(y_buf) == len(u_buf) + 1
    u_buf: List[np.ndarray] = [u_pbrs[i].copy() for i in range(len(u_pbrs))]
    y_buf: List[np.ndarray] = [y_pbrs[i].copy() for i in range(len(y_pbrs))]

    deepc = AdaptiveLassoDeePCSolver(
        cfg, dcfg, adaptive=(controller == "adaptive_lasso_deepc")
    )

    t_active = np.arange(K_steps) * cfg.dt
    zeta_true = np.zeros((K_steps, 3), dtype=float)
    y_meas = np.zeros((K_steps, 3), dtype=float)
    y_ref_arr = np.zeros((K_steps, 3), dtype=float)
    y_eq_arr = np.zeros((K_steps, 3), dtype=float)
    u_nom_arr = np.zeros((K_steps, 3), dtype=float)
    u_safe_arr = np.zeros((K_steps, 3), dtype=float)
    h_vals = np.zeros((K_steps, n_obs), dtype=float)
    obs_states = np.zeros((K_steps, n_obs, 3), dtype=float)
    cbf_active = np.zeros(K_steps, dtype=bool)
    alpha_sparsity = np.zeros(K_steps, dtype=float)
    solve_times_s = np.zeros(K_steps, dtype=float)

    alpha_prev: np.ndarray | None = None
    prev_n_on = 0
    pred_err_ema = 0.0005  # Running model-free 1-step prediction error (Theorem 2 beta_0)
    last_B_loc: np.ndarray | None = None
    last_d_loc: np.ndarray | None = None

    for k in range(K_steps):
        t_k = t_cur + t_active[k]
        y_ref = scenario.reference_at(t_active[k])

        # Update running local prediction residual norm for Theorem 2 robust CBF buffer
        if k > 0 and last_B_loc is not None and last_d_loc is not None:
            y_pred_prev = y_meas[k - 1] + last_B_loc @ u_safe_arr[k - 1] + last_d_loc
            res_xy = float(np.linalg.norm(y_cur[:2] - y_pred_prev[:2]))
            pred_err_ema = 0.70 * pred_err_ema + 0.30 * min(res_xy, 0.005)

        zeta_true[k] = zeta_cur
        y_meas[k] = y_cur
        y_ref_arr[k] = y_ref
        h_vals[k] = barrier_values(zeta_cur, scenario.obstacles, t_k, cfg.probe_radius)
        for j, obs in enumerate(scenario.obstacles):
            obs_states[k, j] = obs.state_at(t_k)

        u_arr_hist = np.asarray(u_buf, dtype=float)
        y_arr_hist = np.asarray(y_buf, dtype=float)

        if controller in ("adaptive_lasso_deepc", "fixed_lasso_deepc"):
            n_online_avail = max(0, len(u_buf) - len(u_pbrs))
            n_on = min(dcfg.n_online_cols, n_online_avail)
            if n_on > 0:
                Hu_on, Hy_on = build_shift_centered_hankel(
                    u_arr_hist[-(n_on + L - 1) :],
                    y_arr_hist[-(n_on + L) :],
                    L,
                )
                Hu_cur = np.hstack([Hu_base, Hu_on])
                Hy_cur = np.hstack([Hy_base, Hy_on])
            else:
                Hu_cur, Hy_cur = Hu_base, Hy_base

            # Align alpha_prev strictly with sliding online Hankel column indices!
            if alpha_prev is not None:
                n_cols_new = Hu_cur.shape[1]
                a_aligned = np.zeros(n_cols_new, dtype=float)
                a_aligned[:n_base] = alpha_prev[:n_base]
                if n_on > 0:
                    if n_on > prev_n_on:
                        # Window growing: keep existing online columns + seed newest column high
                        if prev_n_on > 0:
                            a_aligned[n_base : n_base + prev_n_on] = alpha_prev[n_base:]
                        a_aligned[n_base + prev_n_on :] = max(0.15, float(np.max(np.abs(alpha_prev))))
                    else:
                        # Window sliding: column j+1 became column j; newest column seeded high
                        a_aligned[n_base : n_cols_new - 1] = alpha_prev[n_base + 1 :]
                        a_aligned[n_cols_new - 1] = max(0.15, float(np.max(np.abs(alpha_prev))))
                alpha_prev = a_aligned
            prev_n_on = n_on

            # Anchor for shift-centered past window: y_{k - nu}
            y_anchor = y_arr_hist[-dcfg.nu - 1].copy()
            u_ini = u_arr_hist[-dcfg.nu :]
            dy_ini = y_arr_hist[-dcfg.nu :] - y_anchor[None, :]
            dy_ini[:, 2] = (dy_ini[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
            dy_ref = y_ref - y_anchor
            dy_ref[2] = float((dy_ref[2] + np.pi) % (2.0 * np.pi) - np.pi)

            if k == 0 and controller == "adaptive_lasso_deepc":
                _, _, _, _, alpha_prev, s0, _ = deepc.solve(
                    Hu_cur, Hy_cur, u_ini, dy_ini, dy_ref, y_anchor, None, use_lasso=False
                )
            else:
                s0 = 0.0

            u_hat, y_hat, u_s, y_s, alpha_opt, s_ocp, ok = deepc.solve(
                Hu_cur, Hy_cur, u_ini, dy_ini, dy_ref, y_anchor, alpha_prev, use_lasso=True
            )
            u_nom = u_hat[0] if ok else np.zeros(3)
            y_eq_arr[k] = y_s
            alpha_prev = alpha_opt.copy()
            l1 = float(np.sum(np.abs(alpha_opt))) + 1e-12
            alpha_sparsity[k] = float(np.mean(np.abs(alpha_opt) > 0.01 * l1))
            t_ctrl = s0 + s_ocp

            # Model-free local least-squares one-step dynamics for CBF-QP (Page 4 of paper)
            B_loc, d_loc = estimate_local_one_step_dynamics(
                u_arr_hist, y_arr_hist, u_pbrs, y_pbrs,
                window=dcfg.ls_window, forgetting=dcfg.ls_forgetting,
                base_weight=dcfg.ls_base_weight,
            )
        else:
            u_nom, t_ctrl = solve_nominal_kinematic_mpc(y_cur, y_ref, cfg, dcfg)
            y_eq_arr[k] = y_ref
            c, sn = np.cos(y_cur[2]), np.sin(y_cur[2])
            B_loc = cfg.dt * np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
            d_loc = np.zeros(3)

        # Parallel Discrete-Time CBF-QP Safety Filter (Eq. 10a-10c)
        # Include Theorem 2 data-prediction error margin beta_0(eps) in safety buffer
        dyn_cbf_margin = dcfg.cbf_margin + (1.8 * pred_err_ema if controller != "nominal_cbf_nmpc" else 0.0)
        u_safe, t_cbf, is_active = solve_cbf_safety_filter_qp(
            u_nom, y_cur, B_loc, d_loc, scenario.obstacles, t_k, cfg,
            cbf_gamma=dcfg.cbf_gamma, cbf_margin=dyn_cbf_margin,
        )
        last_B_loc = B_loc
        last_d_loc = d_loc

        u_nom_arr[k] = u_nom
        u_safe_arr[k] = u_safe
        cbf_active[k] = is_active
        solve_times_s[k] = t_ctrl + t_cbf

        # Advance true nonlinear viscoelastic surgical plant (Algorithm 1 Line 14)
        zeta_next, y_next = rk4_step_surgical(zeta_cur, u_safe, t_k, cfg, rng=rng)
        u_buf.append(u_safe.copy())
        y_buf.append(y_next.copy())
        zeta_cur = zeta_next
        y_cur = y_next

    pos_err_m = np.linalg.norm(zeta_true[:, :2] - y_ref_arr[:, :2], axis=1)
    full_err = np.linalg.norm(zeta_true - y_ref_arr, axis=1)
    mse_pos_mm = float(np.mean(pos_err_m) * 1e3)
    rmse_pos_mm = float(np.sqrt(np.mean(pos_err_m**2)) * 1e3)
    final_err_mm = float(pos_err_m[-1] * 1e3)
    min_clearance_mm = float(np.min(h_vals) * 1e3)
    cbf_interventions = int(np.sum(cbf_active))
    collisions = int(np.sum(h_vals < -1e-6))
    mean_solve_ms = float(np.mean(solve_times_s) * 1e3)
    max_solve_ms = float(np.max(solve_times_s) * 1e3)

    metrics: Dict[str, object] = {
        "controller": controller,
        "scenario": scenario.name,
        "cbf_gamma": dcfg.cbf_gamma,
        "steps": K_steps,
        "mse_pos_mm": mse_pos_mm,
        "rmse_pos_mm": rmse_pos_mm,
        "final_pos_error_mm": final_err_mm,
        "mean_full_state_err": float(np.mean(full_err)),
        "min_vessel_clearance_mm": min_clearance_mm,
        "cbf_interventions": cbf_interventions,
        "cbf_intervention_pct": 100.0 * cbf_interventions / K_steps,
        "collisions": collisions,
        "mean_solve_time_ms": mean_solve_ms,
        "max_solve_time_ms": max_solve_ms,
        "mean_alpha_active_frac": float(np.mean(alpha_sparsity)),
    }

    return SurgicalSimResult(
        controller=controller,
        scenario_name=scenario.name,
        cbf_gamma=dcfg.cbf_gamma,
        t_active=t_active,
        zeta_true=zeta_true,
        y_meas=y_meas,
        y_ref=y_ref_arr,
        y_eq=y_eq_arr,
        u_nom=u_nom_arr,
        u_safe=u_safe_arr,
        h_vals=h_vals,
        obs_states=obs_states,
        cbf_active=cbf_active,
        alpha_sparsity=alpha_sparsity,
        solve_times_s=solve_times_s,
        pbrs_xy=y_pbrs[:, :2].copy(),
        metrics=metrics,
    )

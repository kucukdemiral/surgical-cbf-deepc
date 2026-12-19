"""Automated Verification Suite for Safety-Critical Surgical Adaptive-Lasso CBF-DeePC.

Verifies:
  1. Safe PBRS excitation satisfies Definition 2 Persistency of Excitation (full row rank).
  2. Strict zero vessel punctures (h_c >= 0, collisions == 0) across all 3 surgical scenarios
     (Case 1 circular tumor resection, Case 2 soft-to-fibrotic biopsy, Case 3 5-vessel corridor).
  3. Monotone Discrete-Time CBF gamma-sensitivity trade-off: smaller gamma strictly yields
     larger minimum vessel clearance (gamma=0.20 > gamma=0.45 > gamma=0.75).
  4. Adaptive-Lasso CBF-DeePC achieves lower tracking MSE than Fixed-Lasso CBF-DeePC across
     paired randomized trials and strictly beats mismatched Nominal CBF-NMPC in final
     fibrotic-margin steady-state precision.
  5. 3D MuJoCo articulated surgical scene builds and renders valid RGB frames cleanly.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mujoco_env.surgical_scene import render_mujoco_surgical_frames
from src.adaptive_lasso_deepc import (
    DeePCConfig,
    build_shift_centered_hankel,
    collect_safe_pbrs_data,
    run_surgical_simulation,
)
from src.surgical_plant import SurgicalConfig, build_surgical_scenario


def test_pbrs_persistency_of_excitation_rank():
    """Verify safe PBRS calibration satisfies Definition 2 full row rank of H_L(u^d)."""
    cfg = SurgicalConfig()
    dcfg = DeePCConfig()
    sc = build_surgical_scenario("fibrotic_biopsy")
    rng = np.random.default_rng(42)
    u_pbrs, y_pbrs, _, _ = collect_safe_pbrs_data(sc.zeta_init, sc.obstacles, cfg, dcfg, rng)
    L = dcfg.horizon + dcfg.nu
    Hu, _ = build_shift_centered_hankel(u_pbrs, y_pbrs, L)
    rank = int(np.linalg.matrix_rank(Hu, tol=1e-7))
    assert rank == 3 * L


@pytest.mark.parametrize("scenario_name", ["tumor_resection", "fibrotic_biopsy", "multi_vessel_corridor"])
def test_zero_vessel_collisions_across_all_scenarios(scenario_name):
    """Verify strict zero-contact CBF safety across all 3 surgical case studies."""
    cfg = SurgicalConfig()
    dcfg = DeePCConfig()
    sc = build_surgical_scenario(scenario_name)

    res = run_surgical_simulation(sc, "adaptive_lasso_deepc", cfg, dcfg, seed=42)
    m = res.metrics
    assert m["collisions"] == 0
    assert m["min_vessel_clearance_mm"] > 0.0
    assert np.all(res.h_vals >= 0.0)
    # Control inputs strictly obey physical velocity bounds U
    assert np.all(np.abs(res.u_safe) <= cfg.u_max[None, :] + 1e-9)

    # In Case 3, verify every single biopsy target B1-B4 is reached within < 2.0 mm!
    if scenario_name == "multi_vessel_corridor":
        for wx, wy, _ in sc.waypoints:
            min_dist_mm = float(np.min(np.linalg.norm(res.zeta_true[:, :2] - np.array([wx, wy]), axis=1)) * 1e3)
            assert min_dist_mm < 2.0


def test_cbf_gamma_monotonic_clearance_tradeoff():
    """Verify smaller CBF gamma enforces strictly wider minimum vessel clearance."""
    cfg = SurgicalConfig()
    dcfg = DeePCConfig()
    sc = build_surgical_scenario("tumor_resection")

    r_cons = run_surgical_simulation(sc, "adaptive_lasso_deepc", cfg, replace(dcfg, cbf_gamma=0.20), seed=42)
    r_mid = run_surgical_simulation(sc, "adaptive_lasso_deepc", cfg, replace(dcfg, cbf_gamma=0.45), seed=42)
    r_agil = run_surgical_simulation(sc, "adaptive_lasso_deepc", cfg, replace(dcfg, cbf_gamma=0.75), seed=42)

    for r in (r_cons, r_mid, r_agil):
        assert r.metrics["collisions"] == 0

    assert r_cons.metrics["min_vessel_clearance_mm"] > r_mid.metrics["min_vessel_clearance_mm"]
    assert r_mid.metrics["min_vessel_clearance_mm"] > r_agil.metrics["min_vessel_clearance_mm"]


def test_adaptive_lasso_beats_fixed_and_mismatched_nmpc_in_fibrotic_tissue():
    """Verify Adaptive Lasso improves tracking over Fixed Lasso and outperforms mismatched NMPC at fibrotic target."""
    cfg = SurgicalConfig()
    dcfg = DeePCConfig()
    sc = build_surgical_scenario("fibrotic_biopsy")

    # Multi-seed paired check (8 seeds) confirming Adaptive-Lasso superiority
    adapt_mses = []
    fixed_mses = []
    for seed in range(100, 108):
        ra = run_surgical_simulation(sc, "adaptive_lasso_deepc", cfg, dcfg, seed=seed)
        rf = run_surgical_simulation(sc, "fixed_lasso_deepc", cfg, dcfg, seed=seed)
        assert ra.metrics["collisions"] == 0
        adapt_mses.append(ra.metrics["mse_pos_mm"])
        fixed_mses.append(rf.metrics["mse_pos_mm"])

    assert float(np.mean(adapt_mses)) < float(np.mean(fixed_mses))

    # Model-free Adaptive-Lasso beats mismatched dry-kinematic NMPC at fibrotic steady state
    ra_42 = run_surgical_simulation(sc, "adaptive_lasso_deepc", cfg, dcfg, seed=42)
    rn_42 = run_surgical_simulation(sc, "nominal_cbf_nmpc", cfg, dcfg, seed=42)
    assert ra_42.metrics["final_pos_error_mm"] < 0.5 * rn_42.metrics["final_pos_error_mm"]


def test_mujoco_3d_surgical_renderer():
    """Verify 3D MuJoCo articulated laparoscopic scene compiles and renders valid RGB frames."""
    cfg = SurgicalConfig()
    dcfg = DeePCConfig()
    sc = build_surgical_scenario("multi_vessel_corridor")
    res = run_surgical_simulation(sc, "adaptive_lasso_deepc", cfg, dcfg, seed=42)
    frames = render_mujoco_surgical_frames(res, sc, cfg, [0, 100], width=320, height=240)
    assert len(frames) == 2
    assert frames[0].shape == (240, 320, 3)
    assert frames[0].dtype == np.uint8
    assert float(np.std(frames[0])) > 10.0

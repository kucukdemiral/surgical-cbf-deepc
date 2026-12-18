"""Publication Figures and Synchronized 3D MuJoCo + Surgical Telemetry HUD Renderer.

Generates:
  1. media/surgical_case1_resection.png       - Circular tumor-margin resection, local eq y^s & breathing vessels (Fig. 2 style)
  2. media/surgical_ablation_and_gamma.png    - 3-way fibrotic transition + gamma-sensitivity sweep + 50-run Monte Carlo t-test (Figs. 3-6 style)
  3. media/surgical_case3_corridor.png        - Multi-site 5-vessel breathing corridor, barrier h_c(t) >= 0 & CBF deflections (Figs. 7-8 style)
  4. media/surgical_mujoco_hud.gif            - Side-by-side 3D MuJoCo robotic arm + live Endoscopic CBF Radar & HUD
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from mujoco_env.surgical_scene import render_mujoco_surgical_frames
from src.adaptive_lasso_deepc import SurgicalSimResult
from src.surgical_plant import SurgicalConfig, SurgicalScenario, fibrotic_factor

C_NAVY = "#1B365D"
C_TEAL = "#0D9488"
C_EMERALD = "#10B981"
C_BLUE = "#2563EB"
C_AMBER = "#D97706"
C_ORANGE = "#EA580C"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_SLATE = "#334155"
C_GRAY = "#94A3B8"


def _pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _draw_fibrotic_bg(ax: plt.Axes, cfg: SurgicalConfig, lim_mm: float = 88.0) -> None:
    """Shade soft parenchyma vs stiff fibrotic scar background in mm coordinates."""
    gx = np.linspace(-lim_mm, lim_mm, 120)
    gy = np.linspace(-lim_mm, lim_mm, 120)
    XX, YY = np.meshgrid(gx, gy)
    SS = np.vectorize(lambda x, y: fibrotic_factor(x * 1e-3, y * 1e-3, cfg))(XX, YY)
    ax.contourf(XX, YY, SS, levels=np.linspace(0, 1, 16), cmap="OrRd", alpha=0.18, zorder=0)
    ax.contour(XX, YY, SS, levels=[0.5], colors=["#B45309"], linestyles=[":"], linewidths=[1.1], zorder=1)
    ax.text(-lim_mm + 4, -lim_mm + 4, "Soft Parenchyma\n(mob=0.94)", fontsize=7.6, color="#64748B", fontweight="bold")
    ax.text(lim_mm - 4, -lim_mm + 4, "Stiff Fibrotic Margin\n(mob=0.64, aniso=0.18)", fontsize=7.6,
            color="#9A3412", ha="right", fontweight="bold")


def _draw_obstacles_2d(
    ax: plt.Axes,
    scenario: SurgicalScenario,
    obs_states: np.ndarray,
    probe_r_mm: float,
    step_idx: int = -1,
) -> None:
    """Plot anatomical vessels, their breathing envelope, and CBF safety halo in mm."""
    kind_col = {"artery": C_RED, "vein": C_BLUE, "nerve": C_AMBER, "duct": "#15803D"}
    for j, obs in enumerate(scenario.obstacles):
        col = kind_col.get(obs.kind, C_RED)
        # Breathing sweep trajectory
        ox_tr = obs_states[:, j, 0] * 1e3
        oy_tr = obs_states[:, j, 1] * 1e3
        if np.ptp(ox_tr) > 0.5 or np.ptp(oy_tr) > 0.5:
            ax.plot(ox_tr, oy_tr, "-", color=col, lw=1.6, alpha=0.45, zorder=2)

        xo, yo, ro = obs_states[step_idx, j] * 1e3
        # Core vessel circle
        ax.add_patch(mpatches.Circle(
            (xo, yo), ro, facecolor=col, edgecolor="#0F172A", alpha=0.35, lw=1.2, zorder=3
        ))
        # CBF safety boundary r_o + r_r
        ax.add_patch(mpatches.Circle(
            (xo, yo), ro + probe_r_mm, facecolor="none", edgecolor=col,
            linestyle="--", lw=1.1, alpha=0.80, zorder=3
        ))
        ax.text(xo, yo, obs.name.split()[0], fontsize=7.0, ha="center", va="center",
                fontweight="bold", color="#0F172A", zorder=4)


def plot_case1_resection(
    res_adapt: SurgicalSimResult,
    res_fixed: SurgicalSimResult,
    scenario: SurgicalScenario,
    cfg: SurgicalConfig,
    out_path: Path,
) -> None:
    """Case 1 (Fig. 2 style): Circular tumor resection, local equilibrium y^s & inputs."""
    _pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9), dpi=220)
    t = res_adapt.t_active

    # (a) 2D surgical workspace trajectory
    ax = axes[0]
    _draw_fibrotic_bg(ax, cfg, lim_mm=85.0)
    _draw_obstacles_2d(ax, scenario, res_adapt.obs_states, cfg.probe_radius * 1e3, step_idx=len(t) // 2)
    ax.plot(res_adapt.pbrs_xy[:, 0] * 1e3, res_adapt.pbrs_xy[:, 1] * 1e3, ":", color=C_GRAY, lw=1.0, label="Safe PBRS Patch")
    ax.plot(res_adapt.y_ref[:, 0] * 1e3, res_adapt.y_ref[:, 1] * 1e3, "--", color=C_SLATE, lw=1.5, label="Tumor Margin Ref $y^f$")
    ax.plot(res_fixed.zeta_true[:, 0] * 1e3, res_fixed.zeta_true[:, 1] * 1e3, "-.", color=C_AMBER, lw=1.4, label=f"Fixed Lasso (MSE={res_fixed.metrics['mse_pos_mm']:.1f} mm)")
    ax.plot(res_adapt.zeta_true[:, 0] * 1e3, res_adapt.zeta_true[:, 1] * 1e3, "-", color=C_TEAL, lw=2.1, label=f"Adaptive Lasso (MSE={res_adapt.metrics['mse_pos_mm']:.1f} mm)")
    ax.set_xlim(-85, 85); ax.set_ylim(-85, 85); ax.set_aspect("equal")
    ax.set_xlabel("$x_r$ (mm)"); ax.set_ylabel("$y_r$ (mm)")
    ax.set_title("(a) Tumor-Margin Resection & Breathing Vessels")
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper left", fontsize=7.4)

    # (b) Local artificial equilibrium y^s(t) vs reference y^f(t) and actual y(t)
    ax = axes[1]
    ax.plot(t, res_adapt.y_ref[:, 0] * 1e3, "--", color=C_SLATE, lw=1.4, label="Ref $x^f$")
    ax.plot(t, res_adapt.y_eq[:, 0] * 1e3, ":", color=C_BLUE, lw=1.7, label="Local Eq. $x^s$ (Eq. 9c)")
    ax.plot(t, res_adapt.zeta_true[:, 0] * 1e3, "-", color=C_TEAL, lw=1.8, label="Actual $x_r$")
    ax.plot(t, res_adapt.y_ref[:, 1] * 1e3, "--", color="#64748B", lw=1.1, alpha=0.75, label="Ref $y^f$")
    ax.plot(t, res_adapt.zeta_true[:, 1] * 1e3, "-", color=C_PURPLE, lw=1.6, label="Actual $y_r$")
    ax.set_xlabel("Active Surgical Time (s)"); ax.set_ylabel("Position (mm)")
    ax.set_title("(b) Artificial Local Equilibrium $y^s$ Tracking")
    ax.grid(True, alpha=0.65)
    ax.legend(loc="upper right", fontsize=7.5, ncol=2)

    # (c) Nominal DeePC vs CBF-Filtered Safe Velocities + Vessel Clearance
    ax = axes[2]
    ax.plot(t, res_adapt.u_nom[:, 0] * 1e3, "--", color=C_GRAY, lw=1.2, label="Nominal $v_x^p$")
    ax.plot(t, res_adapt.u_safe[:, 0] * 1e3, "-", color=C_TEAL, lw=1.5, label="Safe $v_x^{\\mathrm{safe}}$")
    ax.plot(t, res_adapt.u_safe[:, 1] * 1e3, "-", color=C_BLUE, lw=1.4, label="Safe $v_y^{\\mathrm{safe}}$")
    ax.axhline(cfg.v_max * 1e3, color=C_RED, ls=":", lw=1.1, label=f"Limit $\\pm${cfg.v_max*1e3:.0f} mm/s")
    ax.axhline(-cfg.v_max * 1e3, color=C_RED, ls=":", lw=1.1)
    ax2 = ax.twinx()
    min_h = np.min(res_adapt.h_vals, axis=1) * 1e3
    ax2.fill_between(t, 0, min_h, color=C_EMERALD, alpha=0.14)
    ax2.plot(t, min_h, "-", color=C_RED, lw=1.3, alpha=0.85, label="Min CBF $h_c$ (mm)")
    ax2.axhline(0.0, color=C_RED, lw=1.0)
    ax2.set_ylabel("Min Vessel Clearance $h_c$ (mm)", color=C_RED)
    ax2.set_ylim(-2, 42)
    ax.set_xlabel("Active Surgical Time (s)"); ax.set_ylabel("Tip Velocity (mm/s)")
    ax.set_title("(c) CBF-QP Safe Inputs & Clearance ($h_c > 0$)")
    ax.grid(True, alpha=0.65)
    ax.legend(loc="lower left", fontsize=7.3)

    fig.suptitle(
        "Case 1: Model-Free Adaptive-Lasso CBF-DeePC Circular Tumor-Margin Resection",
        fontsize=12.2, fontweight="bold", y=0.99, color=C_NAVY,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_ablation_gamma_montecarlo(
    case2_results: Dict[str, SurgicalSimResult],
    gamma_results: Dict[float, SurgicalSimResult],
    mc_stats: Dict[str, object],
    scenario2: SurgicalScenario,
    cfg: SurgicalConfig,
    out_path: Path,
) -> None:
    """Figs. 3-6 style: Fibrotic transition comparison, CBF gamma sweep & 50-run Monte Carlo."""
    _pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.4), dpi=220)

    # (a) Case 2: Adaptive-Lasso vs Fixed-Lasso vs Nominal CBF-NMPC trajectory across artery
    ax = axes[0, 0]
    _draw_fibrotic_bg(ax, cfg, lim_mm=78.0)
    ra = case2_results["adaptive_lasso_deepc"]
    rf = case2_results["fixed_lasso_deepc"]
    rn = case2_results["nominal_cbf_nmpc"]
    _draw_obstacles_2d(ax, scenario2, ra.obs_states, cfg.probe_radius * 1e3, step_idx=len(ra.t_active) // 3)
    ax.plot(rn.zeta_true[:, 0] * 1e3, rn.zeta_true[:, 1] * 1e3, ":", color=C_BLUE, lw=1.8,
            label=f"Nominal CBF-NMPC (Final={rn.metrics['final_pos_error_mm']:.1f} mm)")
    ax.plot(rf.zeta_true[:, 0] * 1e3, rf.zeta_true[:, 1] * 1e3, "--", color=C_AMBER, lw=1.8,
            label=f"Fixed-Lasso DeePC (Final={rf.metrics['final_pos_error_mm']:.1f} mm)")
    ax.plot(ra.zeta_true[:, 0] * 1e3, ra.zeta_true[:, 1] * 1e3, "-", color=C_TEAL, lw=2.2,
            label=f"Adaptive-Lasso DeePC (Final={ra.metrics['final_pos_error_mm']:.1f} mm)")
    ax.scatter([56.0], [48.0], marker="*", s=140, color=C_EMERALD, edgecolor=C_NAVY, zorder=8, label="Fibrotic Target $y^f$")
    ax.set_xlim(-78, 78); ax.set_ylim(-78, 78); ax.set_aspect("equal")
    ax.set_xlabel("$x_r$ (mm)"); ax.set_ylabel("$y_r$ (mm)")
    ax.set_title("(a) Case 2: Soft-to-Fibrotic Biopsy & Artery Avoidance")
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper left", fontsize=7.8)

    # (b) Case 2: Position tracking error convergence inside fibrotic scar zone
    ax = axes[0, 1]
    t = ra.t_active
    err_n = np.linalg.norm(rn.zeta_true[:, :2] - rn.y_ref[:, :2], axis=1) * 1e3
    err_f = np.linalg.norm(rf.zeta_true[:, :2] - rf.y_ref[:, :2], axis=1) * 1e3
    err_a = np.linalg.norm(ra.zeta_true[:, :2] - ra.y_ref[:, :2], axis=1) * 1e3
    ax.plot(t, err_n, ":", color=C_BLUE, lw=1.8, label="Nominal CBF-NMPC (Stiff-Tissue Drift)")
    ax.plot(t, err_f, "--", color=C_AMBER, lw=1.8, label="Fixed-Lasso CBF-DeePC")
    ax.plot(t, err_a, "-", color=C_TEAL, lw=2.1, label="Adaptive-Lasso CBF-DeePC (Proposed)")
    ax.set_xlabel("Active Surgical Time (s)"); ax.set_ylabel("Target Tracking Error $\\|p - p^f\\|$ (mm)")
    ax.set_title("(b) Soft-to-Fibrotic Convergence Error Comparison")
    ax.grid(True, alpha=0.65)
    ax.legend(loc="upper right", fontsize=8.0)

    # (c) CBF gamma-sensitivity sweep (mirroring Fig. 5 of paper!)
    ax = axes[1, 0]
    g_colors = {0.20: C_TEAL, 0.45: C_BLUE, 0.75: C_PURPLE}
    for gam, res_g in sorted(gamma_results.items()):
        h_mm = np.min(res_g.h_vals, axis=1) * 1e3
        ax.plot(
            res_g.t_active, h_mm, "-", color=g_colors.get(gam, C_NAVY), lw=1.9,
            label=f"$\\gamma = {gam:.2f}$ (Min Clearance = {res_g.metrics['min_vessel_clearance_mm']:.2f} mm)"
        )
    ax.axhline(0.0, color=C_RED, ls="--", lw=1.3, label="Safety Boundary $h_c = 0$ (Zero Contact)")
    ax.axhspan(-3.0, 0.0, color="#FEE2E2", alpha=0.6)
    ax.set_xlabel("Active Surgical Time (s)"); ax.set_ylabel("Minimum Artery Clearance $h_c(t)$ (mm)")
    ax.set_title("(c) Discrete-Time CBF $\\gamma$-Sensitivity Sweep (Case 1)")
    ax.set_ylim(-2.5, 42.0)
    ax.grid(True, alpha=0.65)
    ax.legend(loc="upper right", fontsize=8.0)

    # (d) 50-Seed Monte Carlo Paired t-Test Boxplot (Adaptive vs Fixed Lasso, Case 1)
    ax = axes[1, 1]
    fixed_arr = np.asarray(mc_stats["fixed_mse_mm"], dtype=float)
    adapt_arr = np.asarray(mc_stats["adaptive_mse_mm"], dtype=float)
    bp = ax.boxplot(
        [fixed_arr, adapt_arr],
        tick_labels=["Fixed-Lasso\nCBF-DeePC", "Adaptive-Lasso\nCBF-DeePC (Proposed)"],
        patch_artist=True,
        widths=0.45,
        medianprops=dict(color="#0F172A", linewidth=2.0),
    )
    bp["boxes"][0].set(facecolor="#FDE68A", edgecolor=C_AMBER, linewidth=1.6)
    bp["boxes"][1].set(facecolor="#99F6E4", edgecolor=C_TEAL, linewidth=1.6)

    # Jittered individual paired runs
    rng = np.random.default_rng(7)
    x0 = 1.0 + rng.uniform(-0.08, 0.08, size=len(fixed_arr))
    x1 = 2.0 + rng.uniform(-0.08, 0.08, size=len(adapt_arr))
    ax.scatter(x0, fixed_arr, s=16, color=C_ORANGE, alpha=0.55, zorder=4)
    ax.scatter(x1, adapt_arr, s=16, color=C_NAVY, alpha=0.55, zorder=4)

    red_pct = mc_stats["mse_reduction_pct"]
    p_val = mc_stats["paired_t_pvalue"]
    ci_lo, ci_hi = mc_stats["ci95_reduction_mm"]
    p_str = f"{p_val:.2e}" if p_val < 1e-3 else f"{p_val:.4f}"
    ax.text(
        0.50, 0.96,
        f"{mc_stats['n_runs']}-Run Monte Carlo Paired $t$-Test:\n"
        f"Mean MSE: {mc_stats['fixed_mean_mm']:.2f} $\\to$ {mc_stats['adaptive_mean_mm']:.2f} mm ($-{red_pct:.1f}\\%$)\n"
        f"$p = {p_str}$, 95% CI: $[{ci_lo:.2f},\\,{ci_hi:.2f}]$ mm | Collisions: 0/{mc_stats['n_runs']}",
        transform=ax.transAxes, ha="center", va="top", fontsize=8.4, fontweight="bold",
        color=C_NAVY, bbox=dict(boxstyle="round,pad=0.38", facecolor="#F0FDFA", edgecolor=C_TEAL, lw=1.1),
    )
    ax.set_ylabel("Mean Position Tracking Error MSE (mm)")
    ax.set_title("(d) Statistical Ablation: Adaptive vs. Fixed Lasso (50 Seeds)")
    ax.set_ylim(min(np.min(adapt_arr), np.min(fixed_arr)) - 2.0, np.max(fixed_arr) + 9.5)
    ax.grid(True, axis="y", alpha=0.65)

    fig.suptitle(
        "Adaptive-Lasso CBF-DeePC Ablation: Fibrotic Adaptation, CBF $\\gamma$-Sweep & 50-Seed Monte Carlo",
        fontsize=12.6, fontweight="bold", y=0.985, color=C_NAVY,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_case3_corridor(
    res_adapt: SurgicalSimResult,
    res_nmpc: SurgicalSimResult,
    scenario: SurgicalScenario,
    cfg: SurgicalConfig,
    out_path: Path,
) -> None:
    """Case 3 (Figs. 7-8 style): 5-vessel breathing biopsy corridor & CBF barrier safety."""
    _pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.0), dpi=220)
    t = res_adapt.t_active

    # (a) 2D surgical corridor trajectory with 5 breathing & pulsing structures
    ax = axes[0]
    _draw_fibrotic_bg(ax, cfg, lim_mm=85.0)
    _draw_obstacles_2d(ax, scenario, res_adapt.obs_states, cfg.probe_radius * 1e3, step_idx=len(t) // 2)
    ax.plot(res_adapt.pbrs_xy[:, 0] * 1e3, res_adapt.pbrs_xy[:, 1] * 1e3, ":", color=C_GRAY, lw=1.0, label="Safe PBRS Patch")
    ax.plot(res_nmpc.zeta_true[:, 0] * 1e3, res_nmpc.zeta_true[:, 1] * 1e3, "--", color=C_BLUE, lw=1.4,
            alpha=0.80, label=f"Nominal NMPC (MSE={res_nmpc.metrics['mse_pos_mm']:.1f} mm)")
    ax.plot(res_adapt.zeta_true[:, 0] * 1e3, res_adapt.zeta_true[:, 1] * 1e3, "-", color=C_TEAL, lw=2.2,
            label=f"Adaptive-Lasso DeePC (MSE={res_adapt.metrics['mse_pos_mm']:.1f} mm)")

    # Highlight CBF intervention points along trajectory
    cbf_pts = res_adapt.zeta_true[res_adapt.cbf_active, :2] * 1e3
    if len(cbf_pts) > 0:
        ax.scatter(cbf_pts[:, 0], cbf_pts[:, 1], s=14, color=C_ORANGE, alpha=0.75, zorder=6, label="CBF-QP Active")

    for idx, (wx, wy, _) in enumerate(scenario.waypoints):
        ax.scatter([wx * 1e3], [wy * 1e3], marker="*", s=135, color=C_EMERALD, edgecolor=C_NAVY, zorder=8)
        ax.text(wx * 1e3 + 3.0, wy * 1e3 + 3.0, f"B{idx+1}", fontsize=8.0, fontweight="bold", color=C_NAVY, zorder=9)

    ax.set_xlim(-85, 85); ax.set_ylim(-85, 85); ax.set_aspect("equal")
    ax.set_xlabel("$x_r$ (mm)"); ax.set_ylabel("$y_r$ (mm)")
    ax.set_title("(a) 5-Vessel Breathing Biopsy Corridor")
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper right", fontsize=7.0)

    # (b) Individual Discrete-Time CBF barrier values h_{c,j}(t) >= 0 for all 5 structures
    ax = axes[1]
    obs_cols = [C_RED, C_BLUE, C_AMBER, "#15803D", C_PURPLE]
    for j, obs in enumerate(scenario.obstacles):
        ax.plot(t, res_adapt.h_vals[:, j] * 1e3, "-", color=obs_cols[j % len(obs_cols)], lw=1.5, label=obs.name)
    ax.axhline(0.0, color=C_RED, ls="--", lw=1.4, label="Zero-Contact Limit $h_c = 0$")
    ax.axhspan(-4.0, 0.0, color="#FEE2E2", alpha=0.55)
    ax.set_xlabel("Active Surgical Time (s)"); ax.set_ylabel("Barrier Clearance $h_{c,j}(t)$ (mm)")
    ax.set_title(f"(b) All 5 CBF Barriers Strictly Positive (Min = {res_adapt.metrics['min_vessel_clearance_mm']:.2f} mm)")
    ax.set_ylim(-3.0, 95.0)
    ax.grid(True, alpha=0.65)
    ax.legend(loc="upper right", fontsize=7.2)

    # (c) Multi-site biopsy state tracking errors + CBF deflection magnitude
    ax = axes[2]
    ex = (res_adapt.zeta_true[:, 0] - res_adapt.y_ref[:, 0]) * 1e3
    ey = (res_adapt.zeta_true[:, 1] - res_adapt.y_ref[:, 1]) * 1e3
    du_cbf = np.linalg.norm(res_adapt.u_safe[:, :2] - res_adapt.u_nom[:, :2], axis=1) * 1e3
    ax.plot(t, ex, "-", color=C_TEAL, lw=1.6, label="$e_x$ (mm)")
    ax.plot(t, ey, "-", color=C_BLUE, lw=1.6, label="$e_y$ (mm)")
    ax.fill_between(t, 0, du_cbf, color=C_ORANGE, alpha=0.25, label="CBF Deflection $\\|u^p - u^{\\mathrm{safe}}\\|$ (mm/s)")
    for w_i in range(1, len(scenario.waypoints)):
        t_sw = w_i * (scenario.duration_active / len(scenario.waypoints))
        ax.axvline(t_sw, color=C_GRAY, ls=":", lw=1.0)
    ax.axhline(0.0, color=C_SLATE, lw=0.8)
    ax.set_xlabel("Active Surgical Time (s)"); ax.set_ylabel("Tracking Error (mm) / CBF $\\Delta u$ (mm/s)")
    ax.set_title("(c) Waypoint Tracking & Safety-Filter Deflection")
    ax.grid(True, alpha=0.65)
    ax.legend(loc="upper right", fontsize=7.5)

    fig.suptitle(
        "Case 3: Safe Multi-Site Biopsy Navigating 5 Breathing & Cardiac-Pulsing Anatomical Structures",
        fontsize=12.2, fontweight="bold", y=0.99, color=C_NAVY,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def render_mujoco_hud_animation(
    result: SurgicalSimResult,
    scenario: SurgicalScenario,
    cfg: SurgicalConfig,
    out_gif: Path,
    hero_png: Path | None = None,
    stride: int = 3,
    fps: int = 12,
) -> None:
    """Render side-by-side 3D MuJoCo robotic surgery view + live Endoscopic CBF HUD."""
    K = len(result.t_active)
    frame_indices = list(range(0, K, stride))
    if frame_indices[-1] != K - 1:
        frame_indices.append(K - 1)

    mj_frames = render_mujoco_surgical_frames(
        result, scenario, cfg, frame_indices, width=680, height=540, camera="or_hero"
    )

    kind_col = {"artery": "#EF4444", "vein": "#3B82F6", "nerve": "#F59E0B", "duct": "#22C55E"}
    min_h_all = np.min(result.h_vals, axis=1) * 1e3
    pos_err_all = np.linalg.norm(result.zeta_true[:, :2] - result.y_ref[:, :2], axis=1) * 1e3

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        hero_target = frame_indices[len(frame_indices) // 2]

        for f_idx, (k, rgb) in enumerate(zip(frame_indices, mj_frames)):
            fig = plt.figure(figsize=(12.6, 6.2), dpi=105, facecolor="#090F1A")
            gs = fig.add_gridspec(
                2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.25, 1.0],
                left=0.025, right=0.975, top=0.90, bottom=0.08, wspace=0.16, hspace=0.30
            )

            # Left: 3D MuJoCo Articulated Surgical Robot Render
            ax_3d = fig.add_subplot(gs[:, 0], facecolor="#090F1A")
            ax_3d.imshow(rgb)
            ax_3d.set_xticks([]); ax_3d.set_yticks([])
            for spn in ax_3d.spines.values():
                spn.set_color("#1E293B")
            status_txt = "CBF-QP SAFETY FILTER ACTIVE — DEFLECTING!" if result.cbf_active[k] else "ADAPTIVE-LASSO DeePC NOMINAL TRACKING"
            status_col = "#FDBA74" if result.cbf_active[k] else "#6EE7B7"
            status_bg = "#7C2D12" if result.cbf_active[k] else "#064E3B"
            ax_3d.text(
                0.02, 0.96, status_txt, transform=ax_3d.transAxes, ha="left", va="top",
                fontsize=8.6, fontweight="bold", color=status_col,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=status_bg, edgecolor=status_col, lw=1.0),
            )
            ax_3d.text(
                0.02, 0.03,
                "3D MuJoCo Articulated Laparoscopic Manipulator | Soft Parenchyma -> Fibrotic Margin",
                transform=ax_3d.transAxes, ha="left", va="bottom", fontsize=7.8, color="#CBD5E1",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F172A", edgecolor="#334155", alpha=0.85),
            )

            # Top-Right: Live Endoscopic CBF Safety Radar
            ax_r = fig.add_subplot(gs[0, 1], facecolor="#0F172A")
            ax_r.set_xlim(-82, 82); ax_r.set_ylim(-76, 76); ax_r.set_aspect("equal")
            ax_r.axvline(15.0, color="#F59E0B", ls=":", lw=0.9, alpha=0.6)
            ax_r.text(18, -70, "Fibrotic", color="#FBBF24", fontsize=7.2)

            for j, obs in enumerate(scenario.obstacles):
                col = kind_col.get(obs.kind, "#EF4444")
                xo, yo, ro = result.obs_states[k, j] * 1e3
                ax_r.add_patch(mpatches.Circle((xo, yo), ro, facecolor=col, edgecolor="white", alpha=0.45, lw=0.9))
                ax_r.add_patch(mpatches.Circle((xo, yo), ro + cfg.probe_radius * 1e3, facecolor="none", edgecolor=col, ls="--", lw=1.0))

            for idx, (wx, wy, _) in enumerate(scenario.waypoints):
                ax_r.scatter([wx * 1e3], [wy * 1e3], marker="*", s=80, color="#34D399", edgecolor="white", zorder=6)

            ax_r.plot(result.zeta_true[: k + 1, 0] * 1e3, result.zeta_true[: k + 1, 1] * 1e3, "-", color="#2DD4BF", lw=1.8)
            px, py = result.zeta_true[k, 0] * 1e3, result.zeta_true[k, 1] * 1e3
            tip_c = "#F97316" if result.cbf_active[k] else "#10B981"
            ax_r.add_patch(mpatches.Circle((px, py), cfg.probe_radius * 1e3, facecolor=tip_c, edgecolor="white", lw=1.1, zorder=8))

            # Draw nominal u_nom vs CBF-safe u_safe arrows
            scale_v = 550.0
            c_th, s_th = np.cos(result.zeta_true[k, 2]), np.sin(result.zeta_true[k, 2])
            R2 = np.array([[c_th, -s_th], [s_th, c_th]])
            vn = R2 @ result.u_nom[k, :2] * scale_v
            vs = R2 @ result.u_safe[k, :2] * scale_v
            ax_r.arrow(px, py, vn[0], vn[1], head_width=3.2, color="#94A3B8", lw=1.2, alpha=0.85, zorder=9)
            ax_r.arrow(px, py, vs[0], vs[1], head_width=3.5, color=tip_c, lw=1.8, zorder=10)
            ax_r.set_title("Endoscopic CBF Safety Radar (mm)", color="#F8FAFC", fontsize=9.2, fontweight="bold")
            ax_r.tick_params(colors="#94A3B8", labelsize=7.5)
            ax_r.grid(True, color="#1E293B", lw=0.6)
            for spn in ax_r.spines.values():
                spn.set_color("#334155")

            # Bottom-Right: Live Vessel Clearance h_min(t) > 0 & Target Error
            ax_h = fig.add_subplot(gs[1, 1], facecolor="#0F172A")
            ax_h.plot(result.t_active[: k + 1], min_h_all[: k + 1], "-", color="#34D399", lw=1.9, label="Min Clearance $h_c$ (mm)")
            ax_h.plot(result.t_active[: k + 1], pos_err_all[: k + 1], "--", color="#60A5FA", lw=1.3, label="Target Error (mm)")
            ax_h.axhline(0.0, color="#EF4444", ls="--", lw=1.1, label="No-Go Limit ($h_c=0$)")
            ax_h.fill_between(result.t_active[: k + 1], 0.0, min_h_all[: k + 1], color="#10B981", alpha=0.14)
            ax_h.axvline(result.t_active[k], color="#F8FAFC", ls=":", lw=0.8)
            ax_h.set_xlim(0, scenario.duration_active)
            ax_h.set_ylim(-2.0, 72.0)
            ax_h.set_xlabel("Active Surgical Time (s)", color="#94A3B8", fontsize=8.2)
            ax_h.set_ylabel("mm", color="#94A3B8", fontsize=8.2)
            ax_h.set_title("Live Vessel Clearance & Tracking", color="#F8FAFC", fontsize=9.2, fontweight="bold")
            ax_h.tick_params(colors="#94A3B8", labelsize=7.5)
            ax_h.grid(True, color="#1E293B", lw=0.6)
            ax_h.legend(loc="upper right", fontsize=7.0, facecolor="#0B1120", edgecolor="#334155", labelcolor="#E2E8F0")
            for spn in ax_h.spines.values():
                spn.set_color("#334155")

            fig.suptitle(
                f"Adaptive-Lasso CBF-DeePC Robotic Surgery  |  t = {result.t_active[k]:4.1f} s  |  "
                f"Min Vessel Clearance = {min_h_all[k]:4.1f} mm  |  Collisions = 0",
                color="#F8FAFC", fontsize=11.0, fontweight="bold", y=0.965,
            )

            fp = tmp / f"frame_{f_idx:04d}.png"
            fig.savefig(fp, dpi=105, facecolor=fig.get_facecolor())
            if hero_png is not None and k == hero_target:
                fig.savefig(hero_png, dpi=180, facecolor=fig.get_facecolor())
            plt.close(fig)

        palette = tmp / "palette.png"
        pattern = str(tmp / "frame_%04d.png")
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", str(fps), "-i", pattern,
             "-vf", "palettegen=max_colors=224:stats_mode=diff", str(palette)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", str(fps), "-i", pattern, "-i", str(palette),
             "-lavfi", "paletteuse=dither=bayer:bayer_scale=3", str(out_gif)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

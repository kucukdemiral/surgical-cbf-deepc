"""Main Reproducible Benchmark, 50-Seed Monte Carlo, MuJoCo 3D & Blender Export Runner.

Usage:
    python -m src.run_benchmark                # Full suite + 50-seed Monte Carlo + MuJoCo GIF + Blender export
    python -m src.run_benchmark --mc-runs 15   # Faster Monte Carlo preview
    python -m src.run_benchmark --skip-gif     # Metrics & static figures only
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy import stats

from .adaptive_lasso_deepc import DeePCConfig, SurgicalSimResult, run_surgical_simulation
from .surgical_plant import SurgicalConfig, build_surgical_scenario, scenario_summary
from .visualize import (
    plot_ablation_gamma_montecarlo,
    plot_case1_resection,
    plot_case3_corridor,
    render_mujoco_hud_animation,
)


def _mc_worker(args: Tuple[int, SurgicalConfig, DeePCConfig]) -> Tuple[float, float, int, int, float]:
    """Run one paired Monte Carlo seed (Adaptive-Lasso vs Fixed-Lasso on Case 2, matching paper)."""
    seed, cfg, dcfg = args
    sc = build_surgical_scenario("fibrotic_biopsy")
    ra = run_surgical_simulation(sc, "adaptive_lasso_deepc", cfg, dcfg, seed=seed)
    rf = run_surgical_simulation(sc, "fixed_lasso_deepc", cfg, dcfg, seed=seed)
    return (
        float(ra.metrics["mse_pos_mm"]),
        float(rf.metrics["mse_pos_mm"]),
        int(ra.metrics["collisions"]),
        int(rf.metrics["collisions"]),
        float(ra.metrics["min_vessel_clearance_mm"]),
    )


def export_blender_trajectory(
    result: SurgicalSimResult,
    scenario_name: str,
    cfg: SurgicalConfig,
    out_path: Path,
) -> None:
    """Export frame-accurate 3D surgical recording for Blender 4.5 photorealistic renderer."""
    sc = build_surgical_scenario(scenario_name)
    payload = {
        "scenario": scenario_name,
        "title": sc.title,
        "dt": cfg.dt,
        "probe_radius_m": cfg.probe_radius,
        "t_active": result.t_active.tolist(),
        "zeta_true": result.zeta_true.tolist(),
        "y_ref": result.y_ref.tolist(),
        "u_nom": result.u_nom.tolist(),
        "u_safe": result.u_safe.tolist(),
        "cbf_active": [bool(x) for x in result.cbf_active],
        "h_vals": result.h_vals.tolist(),
        "obs_states": result.obs_states.tolist(),
        "waypoints": [list(w) for w in sc.waypoints],
        "obstacles_meta": [
            {"name": o.name, "kind": o.kind, "x0": o.x0, "y0": o.y0, "radius0": o.radius0}
            for o in sc.obstacles
        ],
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")


def run_all(mc_runs: int = 50, skip_gif: bool = False) -> Dict[str, object]:
    root = Path(__file__).resolve().parent.parent
    media_dir = root / "media"
    results_dir = root / "results"
    media_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    cfg = SurgicalConfig()
    dcfg = DeePCConfig()

    sc1 = build_surgical_scenario("tumor_resection")
    sc2 = build_surgical_scenario("fibrotic_biopsy")
    sc3 = build_surgical_scenario("multi_vessel_corridor")

    print("1/5 Running 3-way controller benchmarks across Cases 1, 2, and 3...")
    all_res: Dict[str, Dict[str, SurgicalSimResult]] = {}
    for sc in (sc1, sc2, sc3):
        print(f"\n   === {sc.title} ===")
        bucket: Dict[str, SurgicalSimResult] = {}
        for ctrl in ("adaptive_lasso_deepc", "fixed_lasso_deepc", "nominal_cbf_nmpc"):
            res = run_surgical_simulation(sc, ctrl, cfg, dcfg, seed=42)
            bucket[ctrl] = res
            m = res.metrics
            print(
                f"   {ctrl:22s} | MSE={m['mse_pos_mm']:6.2f} mm | Final={m['final_pos_error_mm']:5.2f} mm | "
                f"MinClr={m['min_vessel_clearance_mm']:5.2f} mm | CBF={m['cbf_interventions']:3d} | "
                f"Coll={m['collisions']} | Solve={m['mean_solve_time_ms']:5.2f} ms"
            )
        all_res[sc.name] = bucket

    print("\n2/5 Running Discrete-Time CBF gamma-sensitivity sweep (gamma in {0.20, 0.45, 0.75})...")
    gamma_res: Dict[float, SurgicalSimResult] = {}
    for gam in (0.20, 0.45, 0.75):
        dg = replace(dcfg, cbf_gamma=gam)
        rg = run_surgical_simulation(sc1, "adaptive_lasso_deepc", cfg, dg, seed=42)
        gamma_res[gam] = rg
        print(
            f"   gamma={gam:.2f} | MinClr={rg.metrics['min_vessel_clearance_mm']:5.2f} mm | "
            f"MSE={rg.metrics['mse_pos_mm']:6.2f} mm | CBF={rg.metrics['cbf_interventions']:3d} | "
            f"Coll={rg.metrics['collisions']}"
        )

    print(f"\n3/5 Running {mc_runs}-seed parallel Monte Carlo paired t-test (Adaptive vs Fixed Lasso)...")
    seeds = [100 + s for s in range(mc_runs)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        mc_out = list(pool.map(_mc_worker, [(s, cfg, dcfg) for s in seeds]))

    adapt_mses = np.array([r[0] for r in mc_out], dtype=float)
    fixed_mses = np.array([r[1] for r in mc_out], dtype=float)
    adapt_colls = int(sum(r[2] for r in mc_out))
    fixed_colls = int(sum(r[3] for r in mc_out))
    min_clr_mc = float(min(r[4] for r in mc_out))

    diffs = fixed_mses - adapt_mses
    t_stat, p_val = stats.ttest_rel(fixed_mses, adapt_mses)
    mean_diff = float(np.mean(diffs))
    se_diff = float(np.std(diffs, ddof=1) / np.sqrt(mc_runs))
    t_crit = float(stats.t.ppf(0.975, df=mc_runs - 1))
    ci95 = [mean_diff - t_crit * se_diff, mean_diff + t_crit * se_diff]
    red_pct = float(100.0 * (1.0 - np.mean(adapt_mses) / np.mean(fixed_mses)))

    mc_stats: Dict[str, object] = {
        "n_runs": mc_runs,
        "adaptive_mean_mm": float(np.mean(adapt_mses)),
        "adaptive_std_mm": float(np.std(adapt_mses, ddof=1)),
        "fixed_mean_mm": float(np.mean(fixed_mses)),
        "fixed_std_mm": float(np.std(fixed_mses, ddof=1)),
        "mse_reduction_pct": red_pct,
        "mean_reduction_mm": mean_diff,
        "paired_t_stat": float(t_stat),
        "paired_t_pvalue": float(p_val),
        "ci95_reduction_mm": ci95,
        "adaptive_total_collisions": adapt_colls,
        "fixed_total_collisions": fixed_colls,
        "adaptive_min_clearance_mm": min_clr_mc,
        "adaptive_mse_mm": [round(float(x), 3) for x in adapt_mses],
        "fixed_mse_mm": [round(float(x), 3) for x in fixed_mses],
    }
    print(
        f"   Adaptive Mean={mc_stats['adaptive_mean_mm']:.2f} mm vs Fixed Mean={mc_stats['fixed_mean_mm']:.2f} mm "
        f"(-{red_pct:.1f}%, t={t_stat:.2f}, p={p_val:.2e}, 95% CI=[{ci95[0]:.2f}, {ci95[1]:.2f}] mm, "
        f"Adapt Collisions={adapt_colls}/{mc_runs}, MinClr={min_clr_mc:.2f} mm)"
    )

    print("\n4/5 Exporting Blender 4.5 surgical trajectory & generating publication figures...")
    export_blender_trajectory(
        all_res["multi_vessel_corridor"]["adaptive_lasso_deepc"],
        "multi_vessel_corridor",
        cfg,
        results_dir / "blender_surgical_recording.json",
    )

    plot_case1_resection(
        all_res["tumor_resection"]["adaptive_lasso_deepc"],
        all_res["tumor_resection"]["fixed_lasso_deepc"],
        sc1, cfg, media_dir / "surgical_case1_resection.png",
    )
    plot_ablation_gamma_montecarlo(
        all_res["fibrotic_biopsy"], gamma_res, mc_stats, sc2, cfg,
        media_dir / "surgical_ablation_and_gamma.png",
    )
    plot_case3_corridor(
        all_res["multi_vessel_corridor"]["adaptive_lasso_deepc"],
        all_res["multi_vessel_corridor"]["nominal_cbf_nmpc"],
        sc3, cfg, media_dir / "surgical_case3_corridor.png",
    )

    if not skip_gif:
        print("5/5 Rendering 3D MuJoCo Articulated Surgical Robot + Endoscopic CBF HUD GIF...")
        gif_path = media_dir / "surgical_mujoco_hud.gif"
        render_mujoco_hud_animation(
            all_res["multi_vessel_corridor"]["adaptive_lasso_deepc"],
            sc3, cfg, out_gif=gif_path, hero_png=None, stride=3, fps=12,
        )
        print(f"   Saved {gif_path.name} ({gif_path.stat().st_size / (1024 * 1024):.2f} MB)")

    payload = {
        "surgical_config": scenario_summary(cfg),
        "deepc_config": {
            "horizon": dcfg.horizon,
            "nu": dcfg.nu,
            "pbrs_len": dcfg.pbrs_len,
            "n_base_cols": dcfg.n_base_cols,
            "n_online_cols": dcfg.n_online_cols,
            "Q_diag": list(dcfg.Q_diag),
            "R_diag": list(dcfg.R_diag),
            "P_diag": list(dcfg.P_diag),
            "lambda_sigma": dcfg.lambda_sigma,
            "lambda_l": dcfg.lambda_l,
            "gamma_l": dcfg.gamma_l,
            "eps_lasso": dcfg.eps_lasso,
            "cbf_gamma": dcfg.cbf_gamma,
            "cbf_margin_mm": dcfg.cbf_margin * 1e3,
        },
        "cases": {
            sc_name: {k: v.metrics for k, v in bucket.items()}
            for sc_name, bucket in all_res.items()
        },
        "gamma_sweep": {f"{g:.2f}": r.metrics for g, r in gamma_res.items()},
        "monte_carlo": mc_stats,
    }
    out_json = results_dir / "surgical_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nExported verified metrics to {out_json}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run surgical Adaptive-Lasso CBF-DeePC benchmarks.")
    parser.add_argument("--mc-runs", type=int, default=50, help="Number of Monte Carlo paired runs.")
    parser.add_argument("--skip-gif", action="store_true", help="Skip MuJoCo 3D GIF rendering.")
    args = parser.parse_args()
    run_all(mc_runs=args.mc_runs, skip_gif=args.skip_gif)


if __name__ == "__main__":
    main()
